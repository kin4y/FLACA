"""ToMATo density-mode palette on intact paint (item E-16).

Goal 3 asks for the palette to be discovered, not chosen: on the
pixels the baseline condition label calls intact paint, in
shadow-corrected CIELab, the colours are the density modes that
persist (ToMATo, `gudhi.clustering.tomato`; Chazal, Guibas, Oudot
and Skraba, Persistence-based clustering in Riemannian manifolds,
JACM 2013). The number of colours comes from the persistence
(prominence) gap of the fitted diagram, never from a chosen k and
never from holdout results.

Frozen settings (chosen before the first score, item E-16):
  sample    at most 50,000 intact TRAIN pixels, seed 42
  space     shadow-corrected CIELab (L', a*, b*), CIE units
  scaling   per-channel z-score of the train sample (saved with the
            model; the same scaled space is used at inference)
  graph     knn, k = 25 (including the vertex itself)
  density   logDTM, k_DTM = 50, dim 3, q 3
  threshold midpoint of the largest gap between the sorted finite
            diagram prominences (birth - death); with fewer than two
            finite points there is no gap and nothing merges

GUDHI (MIT, requirements-optional.txt) is needed only to fit a new
model; loading and applying a saved one is pure NumPy, so the
report's --tomato-colour path and its tests work without it (they
fall back / skip when it is absent). The report applies the
unchanged tau-2 colour cleanup (flaca.topology) to the one-hot mode
scores and writes colour 0 only off the final intact mask.
"""
import json
import math
import os

import cv2
import joblib
import numpy as np

from . import scene

TOMATO_VERSION = "tomato-colour-v1"

# frozen before the first score (item E-16); a saved spec must carry
# exactly these values, so a model fitted with different settings is
# refused at load time (the flaca.pixel_model pattern).
#
# k (the knn graph) and k_DTM (the DTM density bandwidth) were chosen
# on the TRAIN sample only, before any holdout number was seen, because
# 8-bit photos leave intact pixels sharing an (a*, b*) pair but
# differing in L': they form 1-D lines in the 3-D space, and a small
# density bandwidth (k_DTM 10) reads those quantization lines as
# ultra-dense filaments that out-compete every pigment (probed on the
# benchmark train sample: a 349-point line at a* -3 / b* 8 became its
# own connected component and a spurious mode). k_DTM 50 smooths past
# the line while still resolving the pigment blobs; k 25 keeps the
# graph one connected component so no filament is isolated. With
# these settings the fit on the benchmark train sample gives 5 modes
# and no filament (recorded in the journal and in the trainer's runs
# dir); the number of colours then comes from the persistence gap,
# not from this choice.
MAX_SAMPLE = 50_000
SEED = 42
GRAPH_TYPE = "knn"
DENSITY_TYPE = "logDTM"
K = 25
K_DTM = 50
DIM = 3
Q = 3
STD_FLOOR = 1e-6


# --------------------------------------------------------------------------------------
# The shadow-corrected CIELab space
# --------------------------------------------------------------------------------------

def shadow_cielab_grids(rgb):
    """Full-image shadow-corrected CIELab: the float64 grids
    (L', a*, b*) with L' = L - Gaussian(L, sigma = max(w,h)/40) -
    flaca.scene's shading, in CIE units. float64 so the trainer and
    the report compute the exact same scaled coordinates."""
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[-1] not in (3, 4) or rgb.dtype != np.uint8:
        raise ValueError("rgb must be a (H, W, 3) uint8 array")
    lab = scene.lab_cv2(rgb).astype(np.float64)
    lab = lab.copy()
    lab[..., 0] -= scene.shading(lab.astype(np.float32))
    ciel = scene.cv2_lab_to_cielab(lab)
    return ciel[..., 0], ciel[..., 1], ciel[..., 2]


def absolute_cielab(rgb):
    """The photo's ABSOLUTE CIELab (L*, a*, b*), CIE units - the
    uncorrected lightness, for RENDERING a discovered palette. The
    fitted modes live in shadow-corrected space (L' = L* - the
    Gaussian blur of L*), and rendering that residual as if it were
    an absolute lightness clips the swatches to near-black (review
    E-16-1 F1). a* and b* are identical in both spaces; only the L
    channel differs."""
    return scene.cv2_lab_to_cielab(scene.lab_cv2(np.asarray(rgb)))


def cielab_to_rgb(lab):
    """One CIELab triple -> an (r, g, b) uint8 tuple (clipped D65)."""
    lab = np.asarray(lab, np.float64).reshape(1, 1, 3)
    out = np.empty_like(lab)
    out[..., 0] = lab[..., 0] * 2.55
    out[..., 1] = lab[..., 1] + 128.0
    out[..., 2] = lab[..., 2] + 128.0
    out = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    rgb = cv2.cvtColor(out, cv2.COLOR_LAB2RGB)
    return tuple(int(v) for v in rgb[0, 0])


# --------------------------------------------------------------------------------------
# The train sample and the frozen scaling
# --------------------------------------------------------------------------------------

def sample_indices(valid_flat, max_px=MAX_SAMPLE, seed=SEED):
    """Deterministic subsample of at most `max_px` flat pixel indices
    from the valid ones: seed-42 choice without replacement, sorted.
    The full set when it fits. A function of the valid mask alone, so
    the fit is reproducible from the labels."""
    idx = np.flatnonzero(np.asarray(valid_flat, bool).ravel())
    if idx.size <= max_px:
        return idx
    rng = np.random.default_rng(seed)
    return np.sort(idx[rng.choice(idx.size, max_px, replace=False)])


def scale_fit(x):
    """Per-channel mean/std of the train sample: the z-score scaling
    that gives L', a* and b* equal weight in the DTM distance. A flat
    channel (std 0) takes STD_FLOOR so the scaled space stays finite.
    Returns (mean (3,), std (3,))."""
    x = np.asarray(x, np.float64)
    if x.ndim != 2 or x.shape[1] != 3 or x.shape[0] == 0:
        raise ValueError(f"sample must be (n, 3), got {x.shape}")
    mean = x.mean(axis=0)
    std = np.maximum(x.std(axis=0), STD_FLOOR)
    return mean, std


def scale_points(x, mean, std):
    """The z-score scaling (and its inverse when std is the floor and
    mean is the channel value: the point comes back at 0)."""
    return (np.asarray(x, np.float64) - np.asarray(mean, np.float64)) \
        / np.asarray(std, np.float64)


def unscale_points(x, mean, std):
    return np.asarray(x, np.float64) * np.asarray(std, np.float64) \
        + np.asarray(mean, np.float64)


# --------------------------------------------------------------------------------------
# The persistence threshold and the fit
# --------------------------------------------------------------------------------------

def merge_threshold_from_diagram(diagram):
    """The ToMATo merge_threshold from the diagram's FINITE points
    only (item E-16: never n_clusters, never holdout results): sort
    the prominences (birth - death) and take the midpoint of the
    largest gap between neighbours - the break between the noise
    prominences and the persistent modes. Fewer than two finite
    points: no gap, threshold 0.0, nothing merges. Deterministic
    (ties to the first largest gap, np.argmax's rule)."""
    d = np.asarray(diagram, np.float64)
    if d.size == 0:
        return 0.0
    prom = np.sort(d[:, 0] - d[:, 1])
    if prom.size < 2:
        return 0.0
    gaps = np.diff(prom)
    i = int(np.argmax(gaps))
    return float(0.5 * (prom[i] + prom[i + 1]))


def gudhi_available():
    """Whether GUDHI (the MIT ToMATo) is installed (the test image
    has no network; tests that fit a real diagram skip without it)."""
    try:
        import gudhi  # noqa: F401
        return True
    except ImportError:
        return False


def fit_tomato(x_lab, mean=None, std=None):
    """Fit the frozen logDTM/kNN ToMATo on the train sample and return
    the discovered palette.

    x_lab: (n, 3) CIELab of the sampled intact train pixels. mean/std:
    the frozen scaling (fit from x_lab itself when None).

    Returns a dict: modes_scaled (K, 3) - each surviving cluster's
    density mode (the point of maximum logDTM weight in the cluster,
    ties to the lower sample index) in the scaled space; modes_lab
    (K, 3) the same in CIELab; threshold; meta (n_leaves, n_cc,
    n_finite, sorted prominences, n_clusters) for the journal.

    Requires GUDHI; raises RuntimeError when it is absent."""
    if not gudhi_available():
        raise RuntimeError("fit_tomato needs GUDHI (pip install --user gudhi==3.13.0)")
    from gudhi.clustering.tomato import Tomato

    x_lab = np.asarray(x_lab, np.float64)
    if x_lab.ndim != 2 or x_lab.shape[1] != 3:
        raise ValueError(f"sample must be (n, 3), got {x_lab.shape}")
    if x_lab.shape[0] < K:
        raise ValueError(f"the sample has {x_lab.shape[0]} points, fewer than k={K}")
    if mean is None or std is None:
        mean, std = scale_fit(x_lab)
    x = scale_points(x_lab, mean, std)

    tomo = Tomato(graph_type=GRAPH_TYPE, density_type=DENSITY_TYPE,
                  k=K, k_DTM=K_DTM, dim=DIM, q=Q)
    tomo.fit(x)
    thr = merge_threshold_from_diagram(tomo.diagram_)
    tomo.merge_threshold_ = thr

    labels = tomo.labels_
    k = int(tomo.n_clusters_)
    weights = tomo.weights_
    modes_scaled = np.zeros((k, 3), np.float64)
    for c in range(k):
        idx = np.flatnonzero(labels == c)
        modes_scaled[c] = x[idx[int(np.argmax(weights[idx]))]]

    prom = np.sort(tomo.diagram_[:, 0] - tomo.diagram_[:, 1])
    return {
        "modes_scaled": modes_scaled,
        "modes_lab": unscale_points(modes_scaled, mean, std),
        "threshold": thr,
        "mean": np.asarray(mean, np.float64),
        "std": np.asarray(std, np.float64),
        "meta": {"n_leaves": int(tomo.n_leaves_),
                 "n_cc": int(len(tomo.max_weight_per_cc_)),
                 "n_finite": int(tomo.diagram_.shape[0]),
                 "prominences": prom,
                 "n_clusters": k},
    }


# --------------------------------------------------------------------------------------
# Inference: nearest surviving mode, in the same scaled space
# --------------------------------------------------------------------------------------

def assign_nearest(x_lab, model, row_chunk=256):
    """Nearest surviving mode of every point, in the SCALED space the
    modes were fitted in (item E-16: nearest mode in the same scaled
    space). Ties go to the lower id, so the result is deterministic.

    model: the dict from tomato_load() (modes_scaled, mean, std).
    x_lab: (n, 3) CIELab (a flat (3n,) grid is reshaped). Returns (n,)
    int32 with ids 1..K."""
    x = scale_points(np.asarray(x_lab, np.float64).reshape(-1, 3),
                     model["mean"], model["std"])
    modes = np.asarray(model["modes_scaled"], np.float64)
    out = np.empty(x.shape[0], np.int32)
    for r0 in range(0, x.shape[0], row_chunk):
        xr = x[r0:r0 + row_chunk]
        d = ((xr[:, None, :] - modes[None, :, :]) ** 2).sum(axis=-1)
        out[r0:r0 + row_chunk] = d.argmin(axis=1) + 1
    return out


def assign_nearest_full(lp, a, b, model, row_chunk=256):
    """assign_nearest over a whole photo: the (h, w) int32 grid of
    mode ids 1..K of the three CIELab grids."""
    h, w = lp.shape
    x = np.stack([np.asarray(lp), np.asarray(a), np.asarray(b)], axis=-1).ravel()
    return assign_nearest(x, model).reshape(h, w)


def mode_one_hot(assign, n_modes):
    """(h, w) int32 mode ids 1..K -> (h, w, K) float32 one-hot: 1.0 on
    the assigned column, 0 elsewhere. The probability grid the
    unchanged tau-2 colour cleanup (flaca.topology.clean_layer) eats."""
    assign = np.asarray(assign)
    if n_modes < 1 or assign.max(initial=0) > n_modes:
        raise ValueError("assign must hold ids in 1..n_modes")
    return np.eye(n_modes + 1, dtype=np.float32)[assign][..., 1:]


def mode_display_lab(assign, lab_abs, model, n_modes):
    """The swatch CIELab of each mode for 02/preview RENDERING: the
    mean ABSOLUTE CIELab of the photo pixels labelled with that mode
    (review E-16-1 F1). The fitted modes' L' is a shadow residual,
    not an absolute lightness, so the swatch lightness comes from the
    photo pixels themselves; a* and b* are the same in both spaces.
    A mode with no labelled pixel falls back to its fitted a*, b* at
    the mean L* of the labelled pixels.

    assign: (h, w) ints, 0 = no label; lab_abs: (h, w, 3) absolute
    CIELab; model: the loaded palette. Returns (n_modes, 3) float64."""
    assign = np.asarray(assign)
    lab_abs = np.asarray(lab_abs, np.float64)
    modes_lab = unscale_points(np.asarray(model["modes_scaled"], np.float64),
                               model["mean"], model["std"])
    out = np.empty((n_modes, 3), np.float64)
    labelled = assign > 0
    base_l = float(lab_abs[..., 0][labelled].mean()) if labelled.any() else 50.0
    for i in range(n_modes):
        m = assign == i + 1
        if m.any():
            out[i] = lab_abs[m].mean(axis=0)
        else:
            out[i] = [base_l, modes_lab[i, 1], modes_lab[i, 2]]
    return out


# --------------------------------------------------------------------------------------
# The saved model: $FLACA_MODELS_DIR/tomato-colour-v1
# --------------------------------------------------------------------------------------

def tomato_model_dir():
    """Where the discovered palette lives: $FLACA_MODELS_DIR/
    tomato-colour-v1 (or the repo's models/ dir). The env var is read
    on every call so tests and the lab can point it elsewhere."""
    base = os.environ.get("FLACA_MODELS_DIR") or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
    return os.path.join(base, TOMATO_VERSION)


def _spec_path():
    return os.path.join(tomato_model_dir(), "spec.json")


def _model_path():
    return os.path.join(tomato_model_dir(), "model.joblib")


def _read_spec(path):
    """spec.json as a dict, or None when it is missing, not JSON, or
    valid JSON that is not an object (the flaca.pixel_model pattern):
    a half-written spec counts as absent, so the report falls back to
    the default colour layer instead of crashing."""
    try:
        with open(path) as f:
            spec = json.load(f)
    except (OSError, ValueError):
        return None
    return spec if isinstance(spec, dict) else None


def _finite_vec3(v):
    """A finite 3-vector of real scalars (not bools, not nesting)."""
    return (isinstance(v, (list, tuple)) and len(v) == 3
            and all(isinstance(x, (int, float)) and not isinstance(x, bool)
                    and math.isfinite(x) for x in v))


def _finite_matrix(v, rows):
    return (isinstance(v, list) and len(v) == rows and
            all(_finite_vec3(r) for r in v))


def _tomato_spec_ok(spec):
    """The frozen-settings + shape checks a spec must pass: the exact
    frozen fit settings (so a model fitted with other k/k_DTM/dim/q or
    a different sample budget is refused), a valid scaling (finite
    std > 0), a finite nonnegative merge threshold, and the modes
    both in the scaled and in the CIELab space, one row per mode."""
    n = spec.get("n_modes")
    return (spec.get("version") == TOMATO_VERSION
            and spec.get("graph_type") == GRAPH_TYPE
            and spec.get("density_type") == DENSITY_TYPE
            and spec.get("k") == K
            and spec.get("k_dtm") == K_DTM
            and spec.get("dim") == DIM
            and spec.get("q") == Q
            and spec.get("max_sample") == MAX_SAMPLE
            and spec.get("seed") == SEED
            and isinstance(n, int) and not isinstance(n, bool) and n >= 1
            and _finite_vec3(spec.get("mean"))
            and _finite_vec3(spec.get("std"))
            and all(x > 0 for x in spec["std"])
            and isinstance(spec.get("merge_threshold"), (int, float))
            and not isinstance(spec.get("merge_threshold"), bool)
            and math.isfinite(spec["merge_threshold"])
            and spec["merge_threshold"] >= 0
            and isinstance(spec.get("n_sampled"), int)
            and spec["n_sampled"] >= K
            and _finite_matrix(spec.get("modes_scaled"), n)
            and _finite_matrix(spec.get("modes_lab"), n))


def _load_model_file(path):
    try:
        return joblib.load(path)
    except Exception:
        return None


def _model_arrays_ok(model):
    """The loaded dict holds the four arrays with the right shapes and
    finite values, a strictly positive scaling, and a nonnegative
    merge threshold (review E-16-1 F3: a zero std would divide by
    zero at assignment, a negative threshold is no persistence-gap
    midpoint). A torn-off archive that joblib still unpacks is absent,
    not a half model, and so is one that will not convert to floats."""
    if not isinstance(model, dict):
        return False
    try:
        ms = np.asarray(model.get("modes_scaled"), np.float64)
        mean = np.asarray(model.get("mean"), np.float64)
        std = np.asarray(model.get("std"), np.float64)
        t = model.get("threshold")
        if isinstance(t, np.ndarray) and t.shape == ():
            t = t.item()
    except (TypeError, ValueError):
        return False
    if ms.ndim != 2 or ms.shape[1] != 3 or ms.shape[0] < 1 \
            or not np.all(np.isfinite(ms)):
        return False
    if mean.shape != (3,) or not np.all(np.isfinite(mean)):
        return False
    if std.shape != (3,) or not np.all(np.isfinite(std)) or not np.all(std > 0):
        return False
    if not isinstance(t, (int, float)) or isinstance(t, bool) \
            or not math.isfinite(t) or t < 0:
        return False
    return True


def _archive_matches_spec(model, spec):
    """The archive's arrays agree with the separately validated spec:
    the same number of mode rows, the same scaling and the same merge
    threshold (review E-16-1 F3). The spec check alone cannot catch
    an archive tampered after the save, and the archive check alone
    cannot catch a rewritten spec, so a pair that disagrees is
    absent, not a half model."""
    try:
        ms = np.asarray(model["modes_scaled"], np.float64)
        mean = np.asarray(model["mean"], np.float64).reshape(3)
        std = np.asarray(model["std"], np.float64).reshape(3)
        t = model["threshold"]
        if isinstance(t, np.ndarray) and t.shape == ():
            t = t.item()
    except (KeyError, TypeError, ValueError):
        return False
    if ms.ndim != 2 or ms.shape[1] != 3 or ms.shape[0] != int(spec["n_modes"]):
        return False
    if not np.array_equal(ms, np.asarray(spec["modes_scaled"], np.float64)):
        return False
    if not np.array_equal(mean, np.asarray(spec["mean"], np.float64)):
        return False
    if not np.array_equal(std, np.asarray(spec["std"], np.float64)):
        return False
    return float(t) == float(spec["merge_threshold"])


def save_tomato_model(model, spec, directory=None):
    """Write model.joblib (the arrays) + spec.json (the frozen
    settings, the scaling, the threshold and both mode tables) under
    `directory` (default tomato_model_dir())."""
    directory = directory or tomato_model_dir()
    os.makedirs(directory, exist_ok=True)
    joblib.dump({"modes_scaled": np.asarray(model["modes_scaled"]),
                 "mean": np.asarray(model["mean"]),
                 "std": np.asarray(model["std"]),
                 "threshold": float(model["threshold"])},
                os.path.join(directory, "model.joblib"))
    with open(os.path.join(directory, "spec.json"), "w") as f:
        json.dump(spec, f, indent=2)


def tomato_status():
    """For the UI and the report: is the discovered palette present
    and loadable? 'available' means spec.json passes
    _tomato_spec_ok AND model.joblib holds the right arrays (a
    corrupt file counts as absent, the flaca.pixel_model pattern)."""
    d = tomato_model_dir()
    if not (os.path.exists(_spec_path()) and os.path.exists(_model_path())):
        return {"available": False, "dir": d}
    spec = _read_spec(_spec_path())
    if spec is None or not _tomato_spec_ok(spec):
        return {"available": False, "dir": d}
    model = _load_model_file(_model_path())
    available = _model_arrays_ok(model) and _archive_matches_spec(model, spec)
    return {"available": bool(available), "n_modes": spec.get("n_modes"),
            "merge_threshold": spec.get("merge_threshold"), "dir": d}


def tomato_load():
    """(model, spec) of the saved palette, or None when it is absent,
    stale (any frozen setting differs, a mode or the scaling is not
    finite) or unreadable: the caller then falls back to the default
    colour layer."""
    if not (os.path.exists(_spec_path()) and os.path.exists(_model_path())):
        return None
    spec = _read_spec(_spec_path())
    if spec is None or not _tomato_spec_ok(spec):
        return None
    model = _load_model_file(_model_path())
    if not _model_arrays_ok(model) or not _archive_matches_spec(model, spec):
        return None
    k = int(spec["n_modes"])
    model = {"modes_scaled": np.asarray(model["modes_scaled"], np.float64)[:k],
             "mean": np.asarray(model["mean"], np.float64).reshape(3),
             "std": np.asarray(model["std"], np.float64).reshape(3),
             "threshold": float(model["threshold"])}
    if model["modes_scaled"].shape != (k, 3):
        return None
    return model, spec
