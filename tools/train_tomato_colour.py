"""Discover the palette with ToMATo on intact paint (item E-16).

    python tools/train_tomato_colour.py --image <photo> \
        --intact <baseline labels/condition.png> \
        --train <dir with split.png> \
        [--models DIR] [--runs DIR]

The frozen one-shot fit (item E-16):
1. The photo at display size (1600 px) and its shadow-corrected
   CIELab (L', a*, b*), CIE units (flaca.scene's shading).
2. Intact paint = the baseline no-flags condition label (--intact,
   value 1); the TRAIN pixels = split.png == 1. Nothing else from
   the labels is read - no draft colour, no holdout.
3. A deterministic seed-42 sample of at most 50,000 of those
   pixels, the per-channel z-score scaling from the sample, and the
   frozen logDTM/kNN ToMATo fit (flaca.tomato_colour: knn k=25,
   logDTM k_DTM=50, dim 3, q 3).
4. merge_threshold = midpoint of the largest gap in the sorted
   finite diagram prominences - never n_clusters, never holdout.
5. The surviving modes, the scaling and the threshold are saved to
   <models>/tomato-colour-v1/ (model.joblib + spec.json); the
   modes, the diagram and the full-frame preview go to --runs.

Deterministic (seed 42, single process, no network). GUDHI is
required here (pip install --user gudhi==3.13.0); the photo and the
labels stay where they are and are never written anywhere else.
"""
import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLBACKEND", "Agg")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from flaca import tomato_colour  # noqa: E402
from flaca.io import load_picture, resize_rgb  # noqa: E402

DISPLAY_PX = 1600


def display_size(w, h):
    s = min(1.0, DISPLAY_PX / max(w, h))
    return int(round(w * s)), int(round(h * s))


def peak_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e6 if sys.platform == "darwin" else r / 1e3


def _grid(path, value):
    """A 1200x1600 label PNG as a bool grid (value == label), resized
    to the display frame when its size differs (nearest)."""
    g = np.array(Image.open(path))
    m = (g == value)
    if m.ndim != 2:
        raise ValueError(f"{path}: expected a single-channel label PNG")
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True)
    ap.add_argument("--intact", required=True,
                    help="baseline labels/condition.png (intact = value 1)")
    ap.add_argument("--train", required=True,
                    help="dir with split.png (1 = train)")
    ap.add_argument("--models", default=None,
                    help="models root (default $FLACA_MODELS_DIR or /lab/models)")
    ap.add_argument("--runs", required=True,
                    help="where modes.json, the preview and metrics.json go")
    args = ap.parse_args()
    models_root = args.models or os.environ.get("FLACA_MODELS_DIR") or "/lab/models"

    t_start = time.perf_counter()
    timings = {}

    pic = load_picture(args.image)
    W, H = pic.size
    dw, dh = display_size(W, H)
    rgb = resize_rgb(pic.rgb, (dw, dh), pic.alpha)

    t0 = time.perf_counter()
    lp, a, b = tomato_colour.shadow_cielab_grids(rgb)
    timings["lab_seconds"] = round(time.perf_counter() - t0, 2)

    intact = _grid(args.intact, 1)
    if intact.shape != (dh, dw):
        intact = cv2.resize(intact.astype(np.uint8), (dw, dh),
                            interpolation=cv2.INTER_NEAREST).astype(bool)
    train = _grid(os.path.join(args.train, "split.png"), 1)
    if train.shape != (dh, dw):
        train = cv2.resize(train.astype(np.uint8), (dw, dh),
                           interpolation=cv2.INTER_NEAREST).astype(bool)

    t0 = time.perf_counter()
    valid = (intact & train).ravel()
    n_intact_train = int(valid.sum())
    idx = tomato_colour.sample_indices(valid, tomato_colour.MAX_SAMPLE,
                                       seed=tomato_colour.SEED)
    sample_lab = np.stack([lp.ravel()[idx], a.ravel()[idx], b.ravel()[idx]],
                          axis=1)
    timings["sample_seconds"] = round(time.perf_counter() - t0, 2)

    t0 = time.perf_counter()
    fit = tomato_colour.fit_tomato(sample_lab)
    timings["fit_seconds"] = round(time.perf_counter() - t0, 2)
    k = fit["meta"]["n_clusters"]
    thr = float(fit["threshold"])

    t0 = time.perf_counter()
    spec = {
        "version": tomato_colour.TOMATO_VERSION,
        "graph_type": tomato_colour.GRAPH_TYPE,
        "density_type": tomato_colour.DENSITY_TYPE,
        "k": tomato_colour.K,
        "k_dtm": tomato_colour.K_DTM,
        "dim": tomato_colour.DIM,
        "q": tomato_colour.Q,
        "max_sample": tomato_colour.MAX_SAMPLE,
        "seed": tomato_colour.SEED,
        "std_floor": tomato_colour.STD_FLOOR,
        "n_sampled": int(sample_lab.shape[0]),
        "n_intact_train": n_intact_train,
        "n_modes": k,
        "merge_threshold": thr,
        "mean": [float(v) for v in fit["mean"]],
        "std": [float(v) for v in fit["std"]],
        "modes_scaled": [[float(v) for v in row] for row in fit["modes_scaled"]],
        "modes_lab": [[float(v) for v in row] for row in fit["modes_lab"]],
        "gudhi_version": __import__("gudhi").__version__,
    }
    model = {"modes_scaled": fit["modes_scaled"], "mean": fit["mean"],
             "std": fit["std"], "threshold": thr}
    model_dir = os.path.join(models_root, tomato_colour.TOMATO_VERSION)
    tomato_colour.save_tomato_model(model, spec, model_dir)
    timings["save_seconds"] = round(time.perf_counter() - t0, 2)

    # preview: the full-frame nearest-mode assignment on the intact
    # pixels, painted in each mode's own CIELab colour
    t0 = time.perf_counter()
    assign = tomato_colour.assign_nearest_full(lp, a, b, model)
    out = (rgb.astype(np.float32) * 0.35)
    lab = np.stack([lp, a, b], axis=-1)
    for i in range(k):
        m = (assign == i + 1) & intact
        out[m] = np.array(tomato_colour.cielab_to_rgb(fit["modes_lab"][i]),
                          np.float32)
    runs = Path(args.runs)
    runs.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(runs / "preview_palette.png")

    model_for_assign = {"modes_scaled": fit["modes_scaled"], "mean": fit["mean"],
                        "std": fit["std"], "threshold": thr}
    sample_ids = tomato_colour.assign_nearest(sample_lab, model_for_assign)
    shares = []
    for i in range(k):
        rgb_c = tomato_colour.cielab_to_rgb(fit["modes_lab"][i])
        shares.append({
            "id": i + 1,
            "lab": [float(v) for v in fit["modes_lab"][i]],
            "scaled": [float(v) for v in fit["modes_scaled"][i]],
            "rgb": "#%02x%02x%02x" % rgb_c,
            "sample_share_pct": round(100.0 * float((sample_ids == i + 1).mean()), 2),
            "intact_train_px": int(((assign == i + 1) & intact).sum()),
        })
    metrics = {
        "image": Path(args.image).name,
        "frame": [dw, dh],
        "n_intact_train": n_intact_train,
        "n_sampled": int(sample_lab.shape[0]),
        "n_modes": k,
        "merge_threshold": thr,
        "meta": {kk: (vv if not isinstance(vv, np.ndarray) else vv.tolist())
                 for kk, vv in fit["meta"].items()},
        "modes": shares,
        "timings": timings,
        "peak_memory_mb": round(peak_mb(), 0),
    }
    (runs / "modes.json").write_text(json.dumps(spec, indent=2))
    (runs / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({"seconds_total": round(time.perf_counter() - t_start, 2),
                      "n_modes": k, "merge_threshold": thr,
                      "n_sampled": int(sample_lab.shape[0])}, indent=None))


if __name__ == "__main__":
    main()
