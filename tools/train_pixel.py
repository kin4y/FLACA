"""Train the compact pixel label model and save it (items E-9, E-10).

    python tools/train_pixel.py --image <photo> --train /lab/benchmark/train \
        --runs /lab/runs/e9-pixel [--layer condition|colour] [--models DIR]

--layer condition (default, item E-9):
1. The 43 per-pixel features (flaca.pixel_features) of the display-size
   photo, written to a memmap (~369 MB for the 1200x1600 frame).
2. Cross-strip validation, both directions: fit on the left train strip
   and validate on the right (left_to_right), then the reverse
   (right_to_left). The strip column of a flat index is x = flat_index %
   width (the E-8 job's split bug, fixed); the train pixels come from
   split.png (1 = train) and only the nonzero condition labels (the
   contract's 0 = unknown/edge is not a class the model learns, item
   E-9). For every SLIC setting (none, 8, 16, 32 px,
   majority vote) the per-class IoU is computed on the validating strip,
   the truth's 0 pixels ignored (the scorer's contract).
3. The (algorithm, SLIC size) with the best mean mIoU over the two
   directions wins; ties go to the smaller SLIC size, then to logreg.
4. The winner is refit on both train strips together (stratified cap of
   200,000 pixels per fit, seed 42) and saved to
   FLACA_MODELS_DIR/pixel-v1/ (or --models). The full-frame prediction
   and the whole validation table go to --runs (metrics.json).

--layer colour (item E-10): the same protocol on the paint palette.
Trains only where the train condition is intact (1) AND the draft
colour is a paint id 1..5, so the scene-region ids 6 (gray / not-mural)
and 7 (not paint) never become paint ids. Each fold predicts on the
held-out strip's intact pixels only, the SLIC majority vote counts
painted pixels only (no merging across loss, stains, not-mural), and
the per-class IoU uses the scorer's seven colour classes (1..7, the
truth's 6/7 scoring 0 by construction - the contract ceiling is 5/7).
The refit saves to FLACA_MODELS_DIR/pixel-colour-v1/ and the
full-frame preview paints ids 1..5 on the saved condition model's
intact pixels (the train condition mask if no condition model is
saved), 0 elsewhere.

Deterministic (fixed seeds, no network); the photo and the train masks
stay in /lab and are never written anywhere else.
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

from flaca import pixel_features, pixel_model, regions  # noqa: E402
from flaca.io import load_picture, resize_rgb  # noqa: E402

DISPLAY_PX = 1600


def display_size(w, h):
    s = min(1.0, DISPLAY_PX / max(w, h))
    return int(round(w * s)), int(round(h * s))


def peak_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e6 if sys.platform == "darwin" else r / 1e3


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True)
    ap.add_argument("--train", required=True, help="dir with condition.png and split.png (1200x1600)")
    ap.add_argument("--runs", required=True, help="where features.mmap, the predictions and metrics.json go")
    ap.add_argument("--layer", choices=("condition", "colour"), default="condition",
                    help="which label layer to train; the colour layer (item E-10) needs "
                         "colour.png in --train and trains only on intact paint with a "
                         "paint id 1..5")
    ap.add_argument("--models", default=None, help="model dir (default: FLACA_MODELS_DIR/pixel-v1 "
                                                   "or /pixel-colour-v1)")
    args = ap.parse_args()
    layer = args.layer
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
    if layer == "colour":
        colour = np.array(Image.open(train_dir / "colour.png"))
        if colour.shape != (h, w):
            raise ValueError(f"colour mask {colour.shape} does not match the display size {(h, w)}")
    else:
        colour = None
    split_p = train_dir / "split.png"
    split = np.array(Image.open(split_p)) if split_p.exists() else None
    if split is not None and split.shape != (h, w):
        raise ValueError(f"split mask {split.shape} does not match the display size {(h, w)}")

    # 1. features -> memmap
    t0 = time.perf_counter()
    feat_path = out / "features.mmap"
    pixel_features.write_features_mmap(rgb, str(feat_path))
    feats = pixel_features.read_features(str(feat_path), (h, w))
    timing["features_seconds"] = round(time.perf_counter() - t0, 2)
    F = pixel_features.N_FEATURES
    flat = feats.reshape(h * w, F)
    ycond = cond.ravel().astype(np.int32)
    y = ycond if layer == "condition" else colour.ravel().astype(np.int32)
    left, right = pixel_model.train_strips(h, w, split)
    classes = (pixel_model.CONDITION_CLASSES if layer == "condition" else pixel_model.COLOUR_CLASSES)
    counts = {int(c): int((y == c).sum()) for c in range(max(int(y.max()) + 1, 5))}
    print(f"features {F} x {h} x {w}: {timing['features_seconds']} s; "
          f"train px {int((y > 0).sum())} "
          f"(left {int(left.sum())}, right {int(right.sum())}); class counts {counts}")

    # 2. cross-strip validation, both directions, all SLIC settings
    t0 = time.perf_counter()
    sp_cache = {s: regions.superpixels(rgb, s)[0] for s in (8, 16, 32)}
    directions = (("left_to_right", left, right), ("right_to_left", right, left))
    iou_classes = (pixel_model.SCORER_COLOUR_CLASSES if layer == "colour"
                   else pixel_model.CONDITION_CLASSES)
    results = {}
    for algo in pixel_model.ALGORITHMS:
        for name, tr_m, va_m in directions:
            tr_m = tr_m.ravel()
            va_m = va_m.ravel()
            Xtr = np.ascontiguousarray(flat[tr_m])
            ytr = y[tr_m]
            if layer == "colour":
                nz = pixel_model.colour_training_mask(ycond[tr_m], ytr)
            else:
                nz = pixel_model.training_mask(ytr)
            Xtr = np.ascontiguousarray(Xtr[nz])
            ytr = ytr[nz]
            sel = pixel_model.stratified_subsample(ytr, pixel_model.MAX_PX_PER_FIT)
            tf = time.perf_counter()
            clf = pixel_model.fit_model(algo, Xtr[sel], ytr[sel])
            fit_s = round(time.perf_counter() - tf, 2)
            pred_all = np.zeros(h * w, np.int32)
            if layer == "colour":
                # as at inference: ids 1..5 are only emitted on the pixels
                # the condition calls intact
                sel_px = va_m & (ycond == pixel_model.INTACT_CONDITION)
                pred_all[sel_px] = clf.predict(np.ascontiguousarray(flat[sel_px]))
            else:
                pred_all[va_m] = clf.predict(np.ascontiguousarray(flat[va_m]))
            # the SLIC vote counts painted (colour) pixels only, so it
            # never merges across loss, stains or not-mural (item E-10)
            valid = (pred_all > 0) if layer == "colour" else va_m
            tables = {}
            for s in pixel_model.SLIC_SIZES:
                if s:
                    pc = pixel_model.slic_labels(sp_cache[s], pred_all, h, w, valid=valid)
                else:
                    pc = pred_all
                tables[str(s)] = pixel_model.validation_iou(pc, y, va_m, classes=iou_classes)
            results[f"{algo}/{name}"] = {
                "fit_seconds": fit_s, "train_px": int(sel.size), "tables": tables}
            print(f"{algo} {name}: fit {fit_s} s; "
                  + "; ".join(f"SLIC {s}: mIoU {t['mIoU']:.4f}" for s, t in tables.items()))
    timing["cross_strip_seconds"] = round(time.perf_counter() - t0, 2)

    # 3. selection: best mean mIoU over the two directions; ties ->
    # the smaller SLIC size, then logreg
    score = {}
    for algo in pixel_model.ALGORITHMS:
        for s in pixel_model.SLIC_SIZES:
            score[f"{algo}/{s}"] = float(np.mean(
                [results[f"{algo}/{name}"]["tables"][str(s)]["mIoU"]
                 for name in ("left_to_right", "right_to_left")]))
    best = max(sorted(score), key=lambda k: (score[k], -int(k.split("/")[1]), k.split("/")[0] == "logreg"))
    algo, size = best.split("/")
    size = int(size)
    print(f"selected {algo} / SLIC {size}: mean cross-strip mIoU {score[best]:.4f}")

    # 4. refit on ALL eligible train pixels of both strips and save
    both = (left | right).ravel()
    Xboth = np.ascontiguousarray(flat[both])
    yboth = y[both]
    if layer == "colour":
        nz = pixel_model.colour_training_mask(ycond[both], yboth)
    else:
        nz = pixel_model.training_mask(yboth)
    Xboth = np.ascontiguousarray(Xboth[nz])
    yboth = yboth[nz]
    sel = pixel_model.stratified_subsample(yboth, pixel_model.MAX_PX_PER_FIT)
    t0 = time.perf_counter()
    clf = pixel_model.fit_model(algo, Xboth[sel], yboth[sel])
    timing["refit_seconds"] = round(time.perf_counter() - t0, 2)
    if layer == "colour":
        default_dir, version = pixel_model.colour_model_dir(), pixel_model.COLOUR_VERSION
    else:
        default_dir, version = pixel_model.model_dir(), pixel_model.PIXEL_VERSION
    models_dir = Path(args.models) if args.models else Path(default_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, models_dir / "model.joblib")
    spec = {
        "version": version,
        "features_version": pixel_features.FEATURES_VERSION,
        "algorithm": algo,
        "slic_size": size,
        "n_features": F,
        "feature_names": list(pixel_features.FEATURE_NAMES),
        "classes": list(classes),
        "max_px_per_fit": pixel_model.MAX_PX_PER_FIT,
        "seed": pixel_model.SEED,
        "train_px": int(sel.size),
        "train_class_counts": {str(c): int((yboth == c).sum()) for c in classes},
        "image": Path(args.image).name,
        "display": [int(h), int(w)],
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "selection": {"score": score, "cross_strip": results},
    }
    (models_dir / "spec.json").write_text(json.dumps(spec, indent=2))
    print(f"saved {models_dir / 'model.joblib'} ({os.path.getsize(models_dir / 'model.joblib') / 1e6:.1f} MB)")

    # 5. full-frame prediction (row chunks) + SLIC cleanup
    t0 = time.perf_counter()
    intact_source = None
    if layer == "colour":
        # as at inference: the adopted condition output decides the intact
        # pixels (item E-10); the train condition mask is the fallback
        cmodel = pixel_model.load()
        if cmodel is not None:
            cclf, cspec = cmodel
            cond_full = pixel_model.predict_rows(cclf, feats)
            cs = int(cspec.get("slic_size", 0))
            if cs:
                cond_full = pixel_model.slic_cleanup(cond_full, rgb, cs)
            intact = (cond_full == pixel_model.INTACT_CONDITION)
            intact_source = f"pixel-v1 ({cspec['algorithm']}, SLIC {cspec['slic_size']})"
        else:
            intact = (ycond == pixel_model.INTACT_CONDITION)
            intact_source = "train condition mask (no saved condition model)"
        pred_full = pixel_model.predict_colour(clf, feats, intact)
    else:
        pred_full = pixel_model.predict_rows(clf, feats)
    if size:
        # colour: the SLIC vote's default valid = pred_full > 0 counts
        # painted pixels only, so it never crosses non-intact pixels
        pred_full = pixel_model.slic_cleanup(pred_full, rgb, size)
    timing["predict_seconds"] = round(time.perf_counter() - t0, 2)
    pred_name = "pred_colour.png" if layer == "colour" else "pred_condition.png"
    Image.fromarray(pred_full.astype(np.uint8)).save(out / pred_name)
    names = pixel_model.COLOUR_NAMES if layer == "colour" else pixel_model.CONTRACT_NAMES
    tints = pixel_model.COLOUR_RGB if layer == "colour" else pixel_model.CONTRACT_COLORS
    tint = rgb.astype(np.float32).copy()
    for c in classes:
        m = pred_full == c
        if m.any():
            tint[m] = 0.45 * rgb[m] + 0.55 * np.array(tints[c], np.float32)
    Image.fromarray(tint.astype(np.uint8)).save(out / (pred_name[:-4] + "_overlay.png"))
    shares = {names[c]: round(float((pred_full == c).sum()) / (h * w) * 100.0, 2) for c in classes}
    if layer == "colour":
        shares["not paint"] = round(float((pred_full == 0).sum()) / (h * w) * 100.0, 2)

    timing["total_seconds"] = round(time.perf_counter() - t_start, 2)
    metrics = {
        "layer": layer,
        "image": Path(args.image).name,
        "display": [int(h), int(w)],
        "n_features": F,
        "feature_names": list(pixel_features.FEATURE_NAMES),
        "train": {"class_counts": counts,
                  "left_px": int(left.sum()), "right_px": int(right.sum()),
                  "nonzero_px": int((y > 0).sum()),
                  "max_px_per_fit": pixel_model.MAX_PX_PER_FIT},
        "cross_strip": results,
        "selection": {"algorithm": algo, "slic_size": size, "score": score},
        "prediction_shares_pct": shares,
        "timing_seconds": timing,
        "peak_memory_mb": round(peak_mb(), 0),
        "models_dir": str(models_dir),
    }
    if intact_source is not None:
        metrics["intact_source"] = intact_source
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({"selected": best, "scores": score, "timing": timing,
                      "peak_memory_mb": metrics["peak_memory_mb"]}))


if __name__ == "__main__":
    main()
