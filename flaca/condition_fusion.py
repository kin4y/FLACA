"""Leak-free stacked-generalization fusion of the two condition models (item E-20).

Pixel-v1 (the 43-feature HGB, item E-9) is better at stain/deposit
(0.523 holdout IoU); pixel-dino-v1 (the 59-feature HGB with 16 streamed
tiled-DINOv2 PCA channels, item E-17) is better at intact, loss and
not-mural, and much less fragmented (0.807 / 1.116 holdout, stain 0.473).
This module tests whether their learned four-class probabilities are
complementary, the way scikit-learn's stacked-generalization recipe
recommends (https://scikit-learn.org/stable/modules/ensemble.html#
stacked-generalization): the meta-classifier is trained on OUT-OF-FOLD
probabilities only - every train row's meta-features come from a base
model that did not fit that row (each train strip gets the opposite
strip's frozen-recipe HGB, with that fold's own train-only DINO PCA;
tools/train_condition_fusion.py). The deployment base models are then
the EXISTING all-TRAIN models, exactly as sklearn's recipe refits the
base estimators on the full training set.

The meta-classifier is ONE fixed class-balanced multinomial logistic
regression (C=1, seed 42, max_iter 2000) on the eight probability
channels [pixel-v1 p1..p4, pixel-dino-v1 p1..p4]. Nothing is tuned on
holdout scores: the only validation is the nested cross-strip proxy the
trainer records (a meta fit on one train strip's OOF rows, scored on the
other strip's OOF rows), and the hidden holdout is the decisive outer
evaluation.

The saved model (FLACA_MODELS_DIR/condition-fusion-v1) is the meta
classifier plus a spec.json that pins the sha256 of the two base
models' model.joblib AND spec.json files. The guarded loader (the
flaca.pixel_dino pattern) refuses to run the fusion unless the on-disk
base models are byte-identical to the pinned ones - so the report can
never fuse something else silently. The model file itself is checked
against the frozen meta recipe as well: a re-saved classifier trained
with other hyperparameters does not load. A stale, incomplete or
corrupt spec or model counts as absent, and the daily report falls
back to the default condition layer instead of crashing.

stain_fuse() (item E-26) is the stain-gated variant: it replaces only
the stain/deposit channel of one four-class probability grid with the
other grid's channel and renormalizes each row, keeping DINO's
relative intact / loss / not-mural probabilities. It is a pure
row-wise operation on already-computed probabilities - no training, no
new model artifact, no spatial blur - and the daily report's
--stain-fusion-condition applies it to the once-computed DINO and
fused probabilities.
"""
import hashlib
import json
import os
import time

import numpy as np

from . import pixel_features
from .pixel_model import SEED

FUSION_VERSION = "condition-fusion-v1"
META_CLASSES = (1, 2, 3, 4)          # the condition contract classes, in order
N_CHANNELS = 8                       # two base models x four class probabilities
# (base model dir, its probability channels): the fixed channel order of
# the meta-features, [pixel-v1 p1..p4, pixel-dino-v1 p1..p4]
BASES = (("pixel-v1", 4), ("pixel-dino-v1", 4))
assert sum(n for _, n in BASES) == N_CHANNELS

# The meta-classifier recipe (item E-20): one fixed class-balanced
# multinomial logistic regression. No tuning, ever: C, the class weight,
# the solver and the regularization contract (pure l2: sklearn 1.8+
# spells penalty through l1_ratio, and 0.0 is l2), the seed and the
# iteration cap are frozen here and stamped into the spec, which the
# loader refuses on a mismatch; the loaded model file is checked
# against the same constants.
META_ALGORITHM = "logreg"
META_C = 1.0
META_CLASS_WEIGHT = "balanced"
META_MAX_ITER = 2000
META_SOLVER = "lbfgs"
META_L1_RATIO = 0.0

# The condition contract's stain/deposit class and its probability
# channel in the META_CLASSES order (item E-26): the one channel the
# stain-gated fusion replaces.
STAIN_CLASS = 3
STAIN_CHANNEL = META_CLASSES.index(STAIN_CLASS)
assert STAIN_CHANNEL == 2

CHANNEL_NAMES = (tuple(f"pixel-v1 p{c}" for c in META_CLASSES)
                 + tuple(f"pixel-dino-v1 p{c}" for c in META_CLASSES))
assert len(CHANNEL_NAMES) == N_CHANNELS


def models_base():
    """$FLACA_MODELS_DIR, else <repo>/models (read at call time, as in
    flaca.pixel_model / flaca.pixel_dino, so tests and the lab can point
    it anywhere)."""
    return os.environ.get("FLACA_MODELS_DIR") or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")


def fusion_model_dir():
    """Where the fusion model lives: $FLACA_MODELS_DIR/condition-fusion-v1
    (or the repo's models/ dir)."""
    return os.path.join(models_base(), FUSION_VERSION)


def sha256_file(path, chunk=1 << 20):
    """The sha256 hex digest of one file, in 1 MiB reads."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def base_model_sha256(name):
    """The sha256 of FLACA_MODELS_DIR/<name>/model.joblib, or None when
    the file is absent: the digest the trainer pins in the fusion spec,
    so the loader can refuse a base model that is no longer the one the
    fusion was built from."""
    p = os.path.join(models_base(), name, "model.joblib")
    if not os.path.exists(p):
        return None
    return sha256_file(p)


def base_spec_sha256(name):
    """The sha256 of FLACA_MODELS_DIR/<name>/spec.json, or None when the
    file is absent: the digest the trainer pins next to the model
    digest. The DINO base's PCA mean/components live in its spec, not
    in model.joblib (review E-20-1 F2), so a spec change alone changes
    four of the eight fusion channels and must be refused too."""
    p = os.path.join(models_base(), name, "spec.json")
    if not os.path.exists(p):
        return None
    return sha256_file(p)


# --------------------------------------------------------------------------------------
# The meta-classifier (the fixed recipe) and row-chunked prediction
# --------------------------------------------------------------------------------------

def fit_meta(X, y):
    """Fit the fixed class-balanced multinomial logistic meta-classifier
    (seed 42, C=1, max_iter 2000) on the out-of-fold probability rows.

    X: (n, 8) float, the two base models' four-class probabilities in
    BASES order; y: (n,) the condition labels (1-4). The lbfgs solver is
    multinomial for more than two classes, so the eight channels feed
    one regularized multinomial model - no one-vs-rest combination."""
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(max_iter=META_MAX_ITER, C=META_C,
                             class_weight=META_CLASS_WEIGHT,
                             solver=META_SOLVER, l1_ratio=META_L1_RATIO,
                             random_state=SEED)
    return clf.fit(np.asarray(X, np.float64), np.asarray(y).ravel())


def predict_proba_rows(meta, p1, p2, row_chunk=128):
    """The meta model's four-class probabilities of the whole frame, in
    row chunks, from the two base models' (h, w, 4) probability grids.

    Returns an (h, w, 4) float32 grid, column i the probability of
    META_CLASSES[i]; the persistence cleanup (flaca.topology) needs the
    probabilities, not the argmax, as in the other condition layers.
    Raises ValueError when the two grids have a different shape."""
    p1 = np.asarray(p1, np.float32)
    p2 = np.asarray(p2, np.float32)
    if p1.shape != p2.shape or p1.ndim != 3 or p1.shape[-1] != 4:
        raise ValueError("p1 and p2 must be (h, w, 4) grids of the same shape")
    h, w = p1.shape[:2]
    out = np.zeros((h, w, len(META_CLASSES)), np.float32)
    for r0 in range(0, h, row_chunk):
        r1 = min(h, r0 + row_chunk)
        X = np.ascontiguousarray(np.concatenate(
            (np.ascontiguousarray(p1[r0:r1]), np.ascontiguousarray(p2[r0:r1])), axis=-1))
        p = meta.predict_proba(X.reshape(-1, N_CHANNELS))
        out[r0:r1] = p.reshape(r1 - r0, w, -1)
    return out


def stain_fuse(p_dino, p_fusion):
    """Replace ONE probability channel - the stain/deposit class - of one
    four-class grid with the other grid's channel, then renormalize every
    row to sum to 1 (item E-26).

    p_dino: (h, w, 4) float, the DINO base's class probabilities in
    META_CLASSES order. Its intact / loss / not-mural channels are kept
    everywhere; its stain channel is the one replaced.
    p_fusion: (h, w, 4) float, the E-20 fused probabilities, whose stain
    channel alone is taken - the learned stain residual the full fusion
    demonstrated (0.617 holdout IoU) at a cost to the other classes
    (loss 0.854 vs DINO's 0.916).

    Every row of the result keeps p_dino's RELATIVE probabilities for
    classes 1/2/4 - the three kept entries and the replaced one are all
    divided by the same row sum, so the kept ratios p_i / p_j (i, j in
    {1, 2, 4}) are unchanged - while its stain/deposit probability is
    exactly p_fusion's. This changes one probability channel: no spatial
    blur, no learned context, nothing refit.

    Returns an (h, w, 4) float32 grid. An all-zero row stays all zero
    (a valid probability row is never all zero, so this only guards
    padded or masked inputs). Raises ValueError when the two grids are
    not (h, w, 4) of the same shape."""
    p_dino = np.asarray(p_dino, np.float32)
    p_fusion = np.asarray(p_fusion, np.float32)
    if (p_dino.shape != p_fusion.shape or p_dino.ndim != 3
            or p_dino.shape[-1] != len(META_CLASSES)):
        raise ValueError("both grids must be (h, w, 4) of the same shape")
    out = p_dino.copy()
    out[..., STAIN_CHANNEL] = p_fusion[..., STAIN_CHANNEL]
    total = out.sum(axis=-1, keepdims=True)
    return np.divide(out, total, out=out, where=total > 0)


# --------------------------------------------------------------------------------------
# The saved model: guarded loader, the flaca.pixel_dino pattern
# --------------------------------------------------------------------------------------

def _spec_path():
    return os.path.join(fusion_model_dir(), "spec.json")


def _model_path():
    return os.path.join(fusion_model_dir(), "model.joblib")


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


def meta_spec_block():
    """The spec.json 'meta' block: the frozen meta-classifier recipe.
    The loader refuses a fusion model trained with any other recipe, so
    a re-tuned meta (a different C, class weight or seed) cannot load
    silently - the item forbids tuning the fusion on holdout scores."""
    return {"algorithm": META_ALGORITHM, "C": META_C,
            "class_weight": META_CLASS_WEIGHT, "max_iter": META_MAX_ITER,
            "seed": SEED}


def _meta_block_ok(spec):
    m = spec.get("meta")
    return (isinstance(m, dict) and m == meta_spec_block())


def _meta_model_ok(clf):
    """The MODEL FILE itself must be the frozen recipe: a
    LogisticRegression with the frozen C, class weight, solver,
    regularization contract (pure l2, l1_ratio 0.0), iteration cap and
    seed (review E-20-1 F1). The spec's meta block alone is not the
    contract - a re-saved model file trained with other hyperparameters
    must not load, whatever the spec claims."""
    from sklearn.linear_model import LogisticRegression
    if not isinstance(clf, LogisticRegression):
        return False
    if clf.solver != META_SOLVER:
        return False
    if not hasattr(clf, "l1_ratio") or clf.l1_ratio != META_L1_RATIO:
        return False
    if clf.C != META_C or clf.max_iter != META_MAX_ITER:
        return False
    if clf.class_weight != META_CLASS_WEIGHT:
        return False
    if clf.random_state != SEED:
        return False
    return True


def _bases_block_ok(spec):
    """The 'bases' block: one entry per pinned base model, each carrying
    the sha256 of that model's model.joblib AND of its spec.json as
    written when the fusion was trained (64-hex strings). Both files
    determine the eight probability channels: the DINO base's PCA lives
    in its spec (review E-20-1 F2)."""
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
    return (spec.get("version") == FUSION_VERSION
            and spec.get("features_version") == pixel_features.FEATURES_VERSION
            and spec.get("classes") == list(META_CLASSES)
            and spec.get("n_channels") == N_CHANNELS
            and spec.get("channel_names") == list(CHANNEL_NAMES)
            and _meta_block_ok(spec)
            and _bases_block_ok(spec))


def _base_models_ok(spec):
    """The guard the item asks for: the on-disk base models must be
    BYTE-IDENTICAL to the ones the fusion was built from - both files
    that determine the eight probability channels: the classifier
    (model.joblib) and the spec (for the DINO base, the PCA
    mean/components, review E-20-1 F2). A retrained or swapped base
    makes the fusion refused and the report falls back."""
    for name, _ in BASES:
        entry = spec["bases"][name]
        for key, fname in (("model_sha256", "model.joblib"),
                           ("spec_sha256", "spec.json")):
            want = entry[key]
            p = os.path.join(models_base(), name, fname)
            if not os.path.exists(p) or sha256_file(p) != want.lower():
                return False
    return True


def spec_block(bases, oof, nested_cross_strip, train_px, train_class_counts,
               image, display):
    """The full spec.json of one fitted fusion model (the trainer's
    side): the frozen meta recipe, the pinned base digests (each base's
    model.joblib AND spec.json), the out-of-fold provenance and the
    nested cross-strip validation table - the only numbers the trainer
    may compute, all on train strips."""
    return {
        "version": FUSION_VERSION,
        "features_version": pixel_features.FEATURES_VERSION,
        "classes": list(META_CLASSES),
        "n_channels": N_CHANNELS,
        "channel_names": list(CHANNEL_NAMES),
        "meta": meta_spec_block(),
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
    of the meta are checked by fusion_load)."""
    info = {"available": False, "reason": None, "dir": fusion_model_dir(),
            "version": FUSION_VERSION, "n_channels": N_CHANNELS}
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
        info["reason"] = "spec is stale or incomplete (version/meta/bases)"
        return info
    if not _base_models_ok(spec):
        info["reason"] = ("a pinned base model or spec is absent or no "
                          "longer byte-identical (pixel-v1 / pixel-dino-v1)")
        return info
    info["available"] = True
    return info


def fusion_load():
    """(meta classifier, spec) of the saved condition-fusion-v1 model,
    or None when it is absent, stale (version/recipe/channel mismatch),
    the pinned base models or specs changed, the model file is corrupt,
    or the model file is not the frozen meta recipe itself (a re-tuned
    classifier dumped over model.joblib, review E-20-1 F1): the caller
    then falls back to the default condition layer. The meta's own
    class order must be META_CLASSES, so the probability grid's columns
    keep their meaning at inference."""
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
