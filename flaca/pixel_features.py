"""Compact per-pixel condition features for the learned condition labels (goal 2a).

A fixed bank of 43 float32 features per pixel (at most 48 by design),
computed from the photo's shadow-corrected CIELab (flaca.scene's shading,
CIE units) plus multi-scale filters and LBP texture. No DINOv2, no
position features: every feature is translation-invariant, so a model fit
on one train strip can read the other strip and the holdout strips.

Feature groups (names in FEATURE_NAMES, index in brackets):
  0-4    colour: L' shadow-corrected lightness, a*, b*, raw L, chroma C
  5-6    Gaussian blur of L' (sigma 2, 5)
  7-8    Laplacian-of-Gaussian of L' (sigma 2, 5)
  9      Sobel gradient magnitude of L'
  10-13  gradient-orientation weights at 0/45/90/135 degrees
  14-15  structure-tensor eigenvalues of L' (sigma 3)
  16-23  Gabor responses, lambda 2.5 and 5, orientations 0/45/90/135
  24-26  local standard deviation (7x7) of L', a*, b*
  27-34  LBP neighbour bits at radius 1 (centre > neighbour, 8 directions)
  35-42  LBP neighbour bits at radius 2
"""
import numpy as np
import cv2

from . import scene

N_FEATURES = 43

FEATURE_NAMES = (
    "lp", "a", "b", "l", "chroma",
    "gauss2", "gauss5",
    "log2", "log5",
    "gmag",
    "go0", "go45", "go90", "go135",
    "st1", "st2",
    "gab0_2", "gab45_2", "gab90_2", "gab135_2",
    "gab0_5", "gab45_5", "gab90_5", "gab135_5",
    "stdlp", "stda", "stdb",
    "lbp1_n", "lbp1_ne", "lbp1_e", "lbp1_se", "lbp1_s", "lbp1_sw", "lbp1_w", "lbp1_nw",
    "lbp2_n", "lbp2_ne", "lbp2_e", "lbp2_se", "lbp2_s", "lbp2_sw", "lbp2_w", "lbp2_nw",
)
assert len(FEATURE_NAMES) == N_FEATURES

# feature bank version: bumped when any feature's values change, so a saved
# model trained on another bank is rejected at load time (flaca.pixel_model
# compares it against spec.json). v2 (2026-12-12): Gabor thetas passed to
# OpenCV in radians (v1 passed degrees), LBP bits keep the full-image
# wrap-around at the photo edges, and HALO covers the measured filter reach.
FEATURES_VERSION = 2

# filter parameters, all in pixels of the working resolution
GAUSS_SIGMAS = (2.0, 5.0)
GABOR_LAMBDAS = (2.5, 5.0)
GABOR_ANGLES_DEG = (0.0, 45.0, 90.0, 135.0)   # OpenCV's theta is radians
GABOR_GAMMA = 0.5
LOCAL_STD_WIN = 7
STRUCTURE_TENSOR_SIGMA = 3.0
LBP_RADII = (1, 2)
# every filter in features_slice reaches at most this many rows beyond its
# own range, so a chunk computed with this halo is identical to the full
# image result (measured on OpenCV 5.0: the sigma-5 Gaussian auto-ksize has
# half-support 20, the Laplacian of it 21, the sigma-3 structure tensor 12;
# the LBP bits are computed on the full grid, not the slice).
HALO = 24


def _validate(rgb):
    rgb = np.asarray(rgb)
    if rgb.ndim not in (2, 3) or rgb.shape[-1] not in (3, 4) or rgb.dtype != np.uint8:
        raise ValueError("rgb must be a (H, W, 3) or (H, W, 4) uint8 array")
    return rgb[..., :3]


def _prepare(rgb):
    """Full-image shadow-corrected CIELab (float32, CIE units) plus the
    raw photo L. The shading (flaca.scene, sigma = max(w,h)/40) needs the
    whole image, so it is computed once here and the row-chunked feature
    passes below only read from these grids."""
    rgb = _validate(rgb)
    lab = scene.lab_cv2(rgb)
    raw_l = (lab[..., 0] / 2.55).astype(np.float32)
    labc = lab.copy()
    labc[..., 0] -= scene.shading(lab)
    ciel = scene.cv2_lab_to_cielab(labc)
    return (ciel[..., 0].astype(np.float32), ciel[..., 1].astype(np.float32),
            ciel[..., 2].astype(np.float32), raw_l)


def _local_std(x, win=LOCAL_STD_WIN):
    mean = cv2.blur(x, (win, win))
    var = cv2.blur(x * x, (win, win)) - mean * mean
    return np.sqrt(np.maximum(var, 0.0))


def _lbp_bits(x, R):
    """8 neighbour bits at radius R: centre > neighbour, the standard
    N, NE, E, SE, S, SW, W, NW order. np.roll wraps at the image border,
    which only affects the outermost R rows/columns."""
    # (shift on axis 0, shift on axis 1) that brings the neighbour into
    # the centre: np.roll(a, s)[i] = a[i - s]
    shifts = ((R, 0), (R, -R), (0, -R), (-R, -R), (-R, 0), (-R, R), (0, R), (R, R))
    return [(x > np.roll(x, shift=(sr, sc), axis=(0, 1))).astype(np.float32)
            for sr, sc in shifts]


def features_slice(lp, a, b, raw_l, row0, row1):
    """The feature rows row0..row1 (exclusive) of one image.

    lp, a, b, raw_l are the full-image grids of _prepare. Each filter is
    applied on a slice with a HALO of context rows on both sides, so the
    returned rows are identical to the full-image computation on EVERY
    row (HALO covers the measured reach of every filter). The LBP bits
    are computed on the full grid, because np.roll's wrap-around at the
    photo edges is part of the full-image semantics; a slice would wrap
    inside the slice instead."""
    h, w = lp.shape
    a0 = max(0, row0 - HALO)
    b0 = min(h, row1 + HALO)
    L = lp[a0:b0]
    A = a[a0:b0]
    B = b[a0:b0]
    RL = raw_l[a0:b0]
    sl = slice(row0 - a0, row1 - a0)

    f = np.empty((b0 - a0, w, N_FEATURES), np.float32)
    i = 0

    def put(ch):
        nonlocal i
        f[..., i] = ch
        i += 1

    put(L)
    put(A)
    put(B)
    put(RL)
    put(np.hypot(A, B).astype(np.float32))

    for s in GAUSS_SIGMAS:
        put(cv2.GaussianBlur(L, (0, 0), s))
    for s in GAUSS_SIGMAS:
        put(cv2.Laplacian(cv2.GaussianBlur(L, (0, 0), s), cv2.CV_32F))

    gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
    gm = np.sqrt(gx * gx + gy * gy)
    put(gm)
    d = gx * gx + gy * gy + 1e-6
    cos2 = (gx * gx - gy * gy) / d          # cos(2*theta), theta of the gradient
    sin2 = (2.0 * gx * gy) / d               # sin(2*theta)
    for c2, s2 in ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)):
        put((gm * 0.5 * (1.0 + c2 * cos2 + s2 * sin2)).astype(np.float32))

    jxx = cv2.GaussianBlur(gx * gx, (0, 0), STRUCTURE_TENSOR_SIGMA)
    jxy = cv2.GaussianBlur(gx * gy, (0, 0), STRUCTURE_TENSOR_SIGMA)
    jyy = cv2.GaussianBlur(gy * gy, (0, 0), STRUCTURE_TENSOR_SIGMA)
    tr = jxx + jyy
    disc = np.sqrt(np.maximum(((jxx - jyy) * 0.5) ** 2 + jxy * jxy, 0.0))
    put((0.5 * tr + disc).astype(np.float32))
    put((0.5 * tr - disc).astype(np.float32))

    for lam in GABOR_LAMBDAS:
        sigma = 0.55 * lam
        ksize = 2 * int(np.ceil(3.0 * sigma)) + 1
        for theta in GABOR_ANGLES_DEG:
            # cv2.getGaborKernel takes theta in RADIANS (verified: the
            # deg2rad(90) kernel equals the 0-degree kernel transposed)
            k = cv2.getGaborKernel((ksize, ksize), sigma, np.deg2rad(theta), lam, GABOR_GAMMA, 0.0)
            put(cv2.filter2D(L, -1, k))

    put(_local_std(L))
    put(_local_std(A))
    put(_local_std(B))

    for R in LBP_RADII:
        for bit in _lbp_bits(lp, R):
            f[..., i] = bit[a0:b0]
            i += 1

    return f[sl]


def compute_features(rgb):
    """The full (H, W, 43) float32 feature stack of one photo."""
    rgb = _validate(rgb)
    lp, a, b, raw_l = _prepare(rgb)
    return features_slice(lp, a, b, raw_l, 0, lp.shape[0])


def write_features_mmap(rgb, path, row_chunk=128):
    """Compute the feature stack row-chunk by chunk into a float32 memmap
    at path, shape (H, W, 43). The chunked computation is identical to
    compute_features (see features_slice); the memmap keeps the working
    set small, so 1200x1600 photos stay far below the session memory
    budget. Returns path."""
    rgb = _validate(rgb)
    lp, a, b, raw_l = _prepare(rgb)
    h, w = lp.shape
    mm = np.memmap(path, dtype=np.float32, mode="w+", shape=(h, w, N_FEATURES))
    for r0 in range(0, h, row_chunk):
        r1 = min(h, r0 + row_chunk)
        mm[r0:r1] = features_slice(lp, a, b, raw_l, r0, r1)
    mm.flush()
    return path


def read_features(path, shape):
    """Open a file written by write_features_mmap; shape is (H, W)."""
    return np.memmap(path, dtype=np.float32, mode="r", shape=shape + (N_FEATURES,))
