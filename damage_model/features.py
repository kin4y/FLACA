"""Per-pixel features in the style of ilastik's pixel classification.

ilastik's default filter set at several scales: Gaussian smoothing, Laplacian of Gaussian, gradient
magnitude, difference of Gaussians, structure tensor eigenvalues and Hessian eigenvalues. The full set
runs on lightness (L*); color (a*, b*) gets Gaussian smoothing only, which is where color carries
information about condition (stains, exposed plaster).
"""
import cv2
import numpy as np

from .config import MAX_SIDE, SIGMAS


def to_working_size(rgb, max_side=MAX_SIDE):
    """Scales an RGB uint8 image so its longer side is at most max_side; returns (image, scale)."""
    h, w = rgb.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1.0:
        rgb = cv2.resize(rgb, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    return rgb, s


def resize_labels(mask, size):
    """Nearest-neighbor resize of a label mask to size (w, h)."""
    if (mask.shape[1], mask.shape[0]) == tuple(size):
        return mask
    return cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)


def _blur(x, s):
    return cv2.GaussianBlur(x, (0, 0), s, borderType=cv2.BORDER_REFLECT)


def _eig2(a, b, c):
    """Eigenvalues (larger, smaller) of the symmetric 2x2 matrices [[a, b], [b, c]]."""
    t = (a + c) * 0.5
    d = np.sqrt(((a - c) * 0.5) ** 2 + b * b)
    return t + d, t - d


def feature_names():
    names = ["L", "a", "b"]
    for s in SIGMAS:
        names += [f"{n}_s{s}" for n in ("L_gauss", "a_gauss", "b_gauss", "L_log", "L_gradmag", "L_dog",
                                         "L_st_max", "L_st_min", "L_hess_max", "L_hess_min")]
    return names


def compute_features(rgb):
    """(H, W, F) float32 features of an RGB uint8 image."""
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
    out = [L, A, B]
    for s in SIGMAS:
        g = _blur(L, s)
        out += [g, _blur(A, s), _blur(B, s)]
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        gxx = cv2.Sobel(g, cv2.CV_32F, 2, 0, ksize=3)
        gyy = cv2.Sobel(g, cv2.CV_32F, 0, 2, ksize=3)
        gxy = cv2.Sobel(g, cv2.CV_32F, 1, 1, ksize=3)
        out.append((gxx + gyy) * s * s)                     # Laplacian of Gaussian (scale-normalized)
        out.append(np.sqrt(gx * gx + gy * gy) * s)          # gradient magnitude
        out.append(g - _blur(L, s * 0.66))                  # difference of Gaussians
        st_s = 2.0 * s                                      # structure tensor, integrated at 2*sigma
        st_max, st_min = _eig2(_blur(gx * gx, st_s), _blur(gx * gy, st_s), _blur(gy * gy, st_s))
        out += [st_max, st_min]
        h_max, h_min = _eig2(gxx, gxy, gyy)                 # Hessian: ridges and valleys (cracks)
        out += [h_max * s * s, h_min * s * s]
    return np.stack(out, axis=-1).astype(np.float32)


N_FEATURES = len(feature_names())
