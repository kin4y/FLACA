"""Loading a trained model and classifying images with it."""
import json

import joblib
import numpy as np

from .config import CLASSES, COLORS, MODELS_DIR
from .features import compute_features, to_working_size

TILE_ROWS = 256  # pixels are classified in strips of rows to bound memory


def model_dir(name):
    return MODELS_DIR / name


def load(name):
    d = model_dir(name)
    if not (d / "forest.joblib").exists():
        raise SystemExit(f"No trained model '{name}' in {d}: run  python -m damage_model.train --name {name}")
    info = json.loads((d / "model.json").read_text())
    return joblib.load(d / "forest.joblib"), info


def classify(forest, rgb, proba=False):
    """Class index per pixel of rgb, at the working resolution. Returns (labels, working rgb[, probabilities])."""
    small, _ = to_working_size(rgb)
    feats = compute_features(small)
    h, w, f = feats.shape
    flat = feats.reshape(-1, f)
    probs = np.empty((h * w, len(forest.classes_)), np.float32)
    step = TILE_ROWS * w
    for i in range(0, h * w, step):
        probs[i:i + step] = forest.predict_proba(flat[i:i + step])
    labels = forest.classes_[probs.argmax(1)].astype(np.uint8).reshape(h, w)
    if proba:
        return labels, small, probs.reshape(h, w, -1)
    return labels, small


def colorize(labels):
    pal = np.array([COLORS[c] for c in CLASSES], np.uint8)
    return pal[np.minimum(labels, len(CLASSES) - 1)]


def overlay(rgb, labels, alpha=0.55):
    """The photo with every non-intact class tinted in its color."""
    out = rgb.astype(np.float32)
    col = colorize(labels).astype(np.float32)
    damaged = labels != CLASSES.index("intact")
    out[damaged] = (1 - alpha) * out[damaged] + alpha * col[damaged]
    return out.astype(np.uint8)
