"""Train the multiscale-context colour model and save it (item E-18).

    python tools/train_pixel_colour_context.py --image <photo> \
        --train /lab/benchmark/train --runs /lab/runs/e18-colour-context \
        [--models DIR]

The goal-3 one-change ablation against the 43-feature palette baseline
(item E-10): the SAME fixed recipe - balanced StandardScaler + multinomial
logistic regression (C=1, max_iter=2000, seed 42) - the SAME eligible
mask (condition intact (1) AND draft colour a paint id 1..5) - the SAME
cross-strip protocol (both directions, held-out-strip-only IoU on the
scorer's seven colour classes) - and SLIC 0. The only change is the
feature bank: the unchanged 43 flaca.pixel_features plus the six
multiscale neighbourhood colour means of flaca.colour_context (Gaussian
means of shadow-corrected L', a*, b* at sigma 8 and 24 pixels).

The saved model is FLACA_MODELS_DIR/pixel-colour-context-v1/ (or --models)
- model.joblib plus spec.json - with a guarded loader
(flaca.colour_context.context_load) that refuses a stale or corrupt spec:
the 49 feature names, the context version and radii, the palette classes
and the fixed recipe must all match. The full-frame prediction and the
cross-strip table go to --runs (metrics.json). Deterministic (fixed seed,
no network); the photo and the train masks stay in /lab.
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

import joblib  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from flaca import colour_context, pixel_features, pixel_model  # noqa: E402
from flaca.io import load_picture, resize_rgb  # noqa: E402

DISPLAY_PX = 1600


def display_size(w, h):
    s = min(1.0, DISPLAY_PX / max(w, h))
    return int(round(w * s)), int(round(h * s))


def peak_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e6 if sys.platform == "darwin" else r / 1e3


def _combined_rows(feats, ctx, idx):
    """The 49-channel rows at flat (row-major) pixel indices idx: the 43
    feature bank plus the 6 context channels, one contiguous (n, 49)
    float32 array for the classifier."""
    h, w = feats.shape[:2]
    y = (idx // w).astype(np.intp)
    x = (idx % w).astype(np.intp)
    return np.ascontiguousarray(np.concatenate(
        (np.ascontiguousarray(feats[y, x]), np.ascontiguousarray(ctx[y, x])), axis=1))


def cross_strip_fold(feats, ctx, tr_m, va_m, ycond, y, runs_dir, name):
    """One cross-strip fold under the frozen E-10 colour protocol.

    The logreg is fit on the fold's train-strip eligible pixels (condition
    intact AND paint id 1..5, the proportional 200,000-pixel cap) and
    scored on the held-out strip's intact pixels only, with the scorer's
    seven colour classes (held-out-only IoU). Returns the fold's metrics
    (fit_seconds, train_px, per_class).
    """
    tr_m = np.asarray(tr_m, bool).ravel()
    va_m = np.asarray(va_m, bool).ravel()
    h, w = feats.shape[:2]
    yc = np.asarray(ycond).ravel().astype(np.int32)
    y = np.asarray(y).ravel().astype(np.int32)
    tr_idx = np.flatnonzero(tr_m)
    va_idx = np.flatnonzero(va_m)
    Xtr = _combined_rows(feats, ctx, tr_idx)
    ytr = y[tr_m]
    nz = pixel_model.colour_training_mask(yc[tr_m], ytr)
    Xtr = np.ascontiguousarray(Xtr[nz])
    ytr = ytr[nz]
    sel = pixel_model.stratified_subsample(ytr, pixel_model.MAX_PX_PER_FIT)
    tf = time.perf_counter()
    clf = pixel_model.fit_model("logreg", Xtr[sel], ytr[sel])
    fit_s = round(time.perf_counter() - tf, 2)
    pred_all = np.zeros(h * w, np.int32)
    # as at inference: ids 1..5 are only emitted on the pixels the
    # condition calls intact
    sel_px = va_m & (yc == pixel_model.INTACT_CONDITION)
    pred_all[sel_px] = clf.predict(_combined_rows(feats, ctx, np.flatnonzero(sel_px)))
    iou = pixel_model.validation_iou(pred_all, y, va_m,
                                     classes=pixel_model.SCORER_COLOUR_CLASSES)
    return {"fit_seconds": fit_s, "train_px": int(sel.size), "per_class": iou}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True)
    ap.add_argument("--train", required=True, help="dir with condition.png, colour.png and split.png (1200x1600)")
    ap.add_argument("--runs", required=True, help="where the mmaps, predictions and metrics.json go")
    ap.add_argument("--models", default=None, help="model dir (default: FLACA_MODELS_DIR/pixel-colour-context-v1)")
    args = ap.parse_args()
    out = Path(args.runs)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    timing = {}

    # the display-size photo (the report's 01_original.jpg frame)
    pic = load_picture(args.image)
    dw, dh = display_size(pic.size[0], pic.size[1])
    rgb = resize_rgb(pic.rgb, (dw, dh), pic.alpha)
    Image.fromarray(rgb).save(out / "photo.jpg", quality=88)
    h, w = rgb.shape[:2]

    train_dir = Path(args.train)
    cond = np.array(Image.open(train_dir / "condition.png"))
    if cond.shape != (h, w):
        raise ValueError(f"condition mask {cond.shape} does not match the display size {(h, w)}")
    colour = np.array(Image.open(train_dir / "colour.png"))
    if colour.shape != (h, w):
        raise ValueError(f"colour mask {colour.shape} does not match the display size {(h, w)}")
    split_p = train_dir / "split.png"
    split = np.array(Image.open(split_p)) if split_p.exists() else None
    if split is not None and split.shape != (h, w):
        raise ValueError(f"split mask {split.shape} does not match the display size {(h, w)}")

    # 1. the unchanged 43-feature bank -> memmap
    t0 = time.perf_counter()
    feat_path = out / "features.mmap"
    pixel_features.write_features_mmap(rgb, str(feat_path))
    feats = pixel_features.read_features(str(feat_path), (h, w))
    timing["features_seconds"] = round(time.perf_counter() - t0, 2)

    # 2. the six multiscale context channels -> memmap (identical border
    #    handling to inference; the chunked result equals the full image)
    t0 = time.perf_counter()
    ctx_path = out / "context.mmap"
    colour_context.write_context_mmap(rgb, str(ctx_path))
    ctx = colour_context.read_context(str(ctx_path), (h, w))
    timing["context_seconds"] = round(time.perf_counter() - t0, 2)

    ycond = cond.ravel().astype(np.int32)
    y = colour.ravel().astype(np.int32)
    left, right = pixel_model.train_strips(h, w, split)
    classes = pixel_model.COLOUR_CLASSES
    counts = {int(c): int((y == c).sum()) for c in range(max(int(y.max()) + 1, 7))}
    eligible = pixel_model.colour_training_mask(ycond, y)
    print(f"features {pixel_features.N_FEATURES} + context {colour_context.N_CONTEXT} "
          f"= {colour_context.N_FEATURES} x {h} x {w}; "
          f"eligible paint px {int(eligible.sum())} "
          f"(left {int(left.sum())}, right {int(right.sum())}); class counts {counts}")

    # 3. cross-strip validation: logreg only, SLIC 0 only, both
    #    directions, held-out-only seven-class IoU (the frozen E-10 protocol)
    t0 = time.perf_counter()
    results = {}
    for name, tr_m, va_m in (("left_to_right", left, right), ("right_to_left", right, left)):
        fold = cross_strip_fold(feats, ctx, tr_m, va_m, ycond, y, str(out), name)
        iou = fold["per_class"]
        results[name] = {
            "fit_seconds": fold["fit_seconds"],
            "train_px": fold["train_px"],
            "per_class": {str(k): v for k, v in iou.items()},
        }
        print(f"logreg {name}: fit {fold['fit_seconds']} s; mIoU {iou['mIoU']:.4f} "
              f"(" + ", ".join(f"c{c} {iou[c]:.3f}" for c in pixel_model.SCORER_COLOUR_CLASSES) + ")")
    timing["cross_strip_seconds"] = round(time.perf_counter() - t0, 2)
    mean_miou = float(np.mean([results[n]["per_class"]["mIoU"]
                               for n in ("left_to_right", "right_to_left")]))
    print(f"cross-strip mean mIoU (logreg, SLIC 0, both directions): {mean_miou:.4f}")

    # 4. refit on both strips (the proportional 200k cap) and save
    both_idx = np.flatnonzero((left | right).ravel())
    Xboth = _combined_rows(feats, ctx, both_idx)
    yboth = y[(left | right).ravel()]
    nz = pixel_model.colour_training_mask(ycond[(left | right).ravel()], yboth)
    Xboth = np.ascontiguousarray(Xboth[nz])
    yboth = yboth[nz]
    sel = pixel_model.stratified_subsample(yboth, pixel_model.MAX_PX_PER_FIT)
    t0 = time.perf_counter()
    clf = pixel_model.fit_model("logreg", Xboth[sel], yboth[sel])
    timing["refit_seconds"] = round(time.perf_counter() - t0, 2)
    default_dir = colour_context.context_model_dir()
    models_dir = Path(args.models) if args.models else Path(default_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, models_dir / "model.joblib")
    spec = {
        "version": colour_context.CONTEXT_MODEL_VERSION,
        "features_version": pixel_features.FEATURES_VERSION,
        "context_version": colour_context.CONTEXT_VERSION,
        "context_sigmas": list(colour_context.SIGMAS),
        "algorithm": "logreg", "slic_size": 0,
        "n_features": colour_context.N_FEATURES,
        "feature_names": list(colour_context.FEATURE_NAMES),
        "classes": [int(c) for c in clf.classes_],
        "max_px_per_fit": pixel_model.MAX_PX_PER_FIT,
        "seed": pixel_model.SEED,
        "train_px": int(sel.size),
        "train_class_counts": {str(c): int((yboth == c).sum()) for c in classes},
        "cross_strip_mean_miou": mean_miou,
        "image": Path(args.image).name,
        "display": [int(h), int(w)],
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "selection": {"algorithm": "logreg", "slic_size": 0,
                      "cross_strip_mean_miou": mean_miou,
                      "cross_strip": results},
    }
    (models_dir / "spec.json").write_text(json.dumps(spec, indent=2))
    print(f"saved {models_dir / 'model.joblib'} ({os.path.getsize(models_dir / 'model.joblib') / 1e6:.2f} MB)")

    # 5. full-frame preview: ids 1..5 on the train condition's intact
    #    pixels, 0 elsewhere (the report applies the adopted condition)
    t0 = time.perf_counter()
    intact = (ycond == pixel_model.INTACT_CONDITION).reshape(h, w)
    pred_full = colour_context.predict_rows(clf, feats, ctx).reshape(h, w)
    pred_full = np.where(intact, pred_full, 0).astype(np.uint8)
    timing["predict_seconds"] = round(time.perf_counter() - t0, 2)
    Image.fromarray(pred_full).save(out / "pred_colour.png")
    names = pixel_model.COLOUR_NAMES
    tints = pixel_model.COLOUR_RGB
    tint = rgb.astype(np.float32).copy()
    for c in classes:
        m = pred_full == c
        if m.any():
            tint[m] = 0.45 * rgb[m] + 0.55 * np.array(tints[c], np.float32)
    Image.fromarray(tint.astype(np.uint8)).save(out / "pred_colour_overlay.png")
    shares = {names[c]: round(float((pred_full == c).sum()) / (h * w) * 100.0, 2) for c in classes}
    shares["not paint"] = round(float((pred_full == 0).sum()) / (h * w) * 100.0, 2)

    timing["total_seconds"] = round(time.perf_counter() - t_start, 2)
    metrics = {
        "layer": "colour",
        "image": Path(args.image).name,
        "display": [int(h), int(w)],
        "n_features": colour_context.N_FEATURES,
        "feature_names": list(colour_context.FEATURE_NAMES),
        "context_version": colour_context.CONTEXT_VERSION,
        "context_sigmas": list(colour_context.SIGMAS),
        "train": {"class_counts": counts,
                  "left_px": int(left.sum()), "right_px": int(right.sum()),
                  "eligible_px": int(eligible.sum()),
                  "max_px_per_fit": pixel_model.MAX_PX_PER_FIT},
        "cross_strip": results,
        "selection": {"algorithm": "logreg", "slic_size": 0,
                      "cross_strip_mean_miou": mean_miou},
        "prediction_shares_pct": shares,
        "timing_seconds": timing,
        "peak_memory_mb": round(peak_mb(), 0),
        "models_dir": str(models_dir),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({"cross_strip_mean_miou": mean_miou, "timing": timing,
                      "peak_memory_mb": metrics["peak_memory_mb"]}))


if __name__ == "__main__":
    main()
