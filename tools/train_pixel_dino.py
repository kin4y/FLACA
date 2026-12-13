"""Train the tiled-DINOv2 condition model and save it (item E-17).

    python tools/train_pixel_dino.py --image <photo> --train /lab/benchmark/train \
        --runs /lab/runs/e17-dino-condition [--models DIR]

The one-change ablation of goal 2c against the 43-feature baseline
(item E-9): the SAME HGB recipe, the SAME corrected protocol -
cross-strip validation in both directions scored on the held-out strip
only (flaca.pixel_model.validation_iou), each validation fold's DINO
PCA fitted on that fold's own train strip's tokens only (review
E-17-1 F1), seed 42, the proportional 200,000-pixel cap per fit, the
nonzero condition labels only - and SLIC 0, the cleanup the report
applies with its frozen persistence scale.
The only change is the feature bank: the unchanged 43 flaca.pixel_
features plus 16 channels of the frozen DINOv2 ViT-S/14, run on native
518x518 tiles with 50 % overlap and edge-anchored tiles, projected by
a deterministic PCA fitted on the tokens centred in the TRAIN strips
only and streamed to a memmap (flaca.pixel_dino). The saved model's
PCA is fitted on both train strips; each validation fold gets its own
PCA fitted on its own train strip and its own memmap, so the held-out
strip's tokens never shape the features that fold is scored on. No
position features, no holdout pixel anywhere in the fit, no network
(the weights are the pinned Apache-2.0 file, checked by sha256 in
flaca.features).

Saves FLACA_MODELS_DIR/pixel-dino-v1/ (or --models): model.joblib plus
spec.json (the 59 feature names, the frozen tiling parameters, the
pinned weights' identity and the train-only PCA). The full-frame
prediction and the validation table go to --runs (metrics.json).
Deterministic (fixed seeds; the PCA uses svd_solver='full', no random
step); the photo and the train masks stay in /lab.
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

from flaca import pixel_dino, pixel_features, pixel_model  # noqa: E402
from flaca.io import load_picture, resize_rgb  # noqa: E402

DISPLAY_PX = 1600


def display_size(w, h):
    s = min(1.0, DISPLAY_PX / max(w, h))
    return int(round(w * s)), int(round(h * s))


def peak_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e6 if sys.platform == "darwin" else r / 1e3


def _combined_rows(feats, dino, idx):
    """The 59-channel rows at flat (row-major) pixel indices idx: the
    43 feature bank plus the 16 DINO channels, one contiguous (n, 59)
    float32 array for the classifier."""
    h, w = feats.shape[:2]
    y = (idx // w).astype(np.intp)
    x = (idx % w).astype(np.intp)
    return np.ascontiguousarray(np.concatenate(
        (np.ascontiguousarray(feats[y, x]), np.ascontiguousarray(dino[y, x])), axis=1))


def fold_pca(tokens, tr_m):
    """The fold's DINO PCA: fitted on the tokens centred in THIS fold's
    train strip only (review E-17-1 F1 - the held-out strip's tokens
    must not shape the features the fold is scored on). Returns
    (mean, components, evr, n_tokens)."""
    t_tr = pixel_dino.train_tokens(tokens, tr_m)
    mean, comp, evr = pixel_dino.fit_pca(t_tr)
    return mean, comp, evr, int(t_tr.shape[0])


def cross_strip_fold(tokens, feats, rgb, tr_m, va_m, ycond, runs_dir, name):
    """One cross-strip fold under the corrected E-9 protocol.

    The DINO PCA is fitted on the fold's own train tokens only and
    streamed to its own memmap (runs_dir/dino_<name>.mmap); the HGB is
    fit on the fold's train rows and scored on the held-out strip only.
    Returns the fold's metrics (fit_seconds, train_px, per_class,
    train_tokens) plus the PCA it used (pca_mean, pca_comp, pca_evr) so
    a test can verify the train-only fitting."""
    tr_m = np.asarray(tr_m, bool)
    va_m = np.asarray(va_m, bool)
    h, w = feats.shape[:2]
    yc = np.asarray(ycond).ravel()
    mean, comp, evr, n_tok = fold_pca(tokens, tr_m)
    dino_path = os.path.join(runs_dir, f"dino_{name}.mmap")
    if not pixel_dino.compute_dino_channels(rgb, mean, comp, dino_path):
        raise SystemExit("compute_dino_channels failed: torch or the weights went missing")
    dino = pixel_dino.read_dino(dino_path, (h, w))
    tr_idx = np.flatnonzero(tr_m.ravel())
    va_idx = np.flatnonzero(va_m.ravel())
    Xtr = _combined_rows(feats, dino, tr_idx)
    ytr = yc[tr_m.ravel()]
    nz = pixel_model.training_mask(ytr)
    Xtr = np.ascontiguousarray(Xtr[nz])
    ytr = ytr[nz]
    sel = pixel_model.stratified_subsample(ytr, pixel_model.MAX_PX_PER_FIT)
    tf = time.perf_counter()
    clf = pixel_model.fit_model("hgb", Xtr[sel], ytr[sel])
    fit_s = round(time.perf_counter() - tf, 2)
    pred_all = np.zeros(h * w, np.int32)
    pred_all[va_m.ravel()] = clf.predict(_combined_rows(feats, dino, va_idx))
    iou = pixel_model.validation_iou(pred_all, yc, va_m,
                                     classes=pixel_model.CONDITION_CLASSES)
    return {"fit_seconds": fit_s, "train_px": int(sel.size), "per_class": iou,
            "train_tokens": n_tok, "pca_mean": mean, "pca_comp": comp, "pca_evr": evr}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True)
    ap.add_argument("--train", required=True, help="dir with condition.png and split.png (1200x1600)")
    ap.add_argument("--runs", required=True, help="where the mmaps, predictions and metrics.json go")
    ap.add_argument("--models", default=None, help="model dir (default: FLACA_MODELS_DIR/pixel-dino-v1)")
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

    # 2. the DINO tiles (the raw tokens are computed once; the PCA is
    #    fitted per fold below and on all-TRAIN for the saved model)
    t0 = time.perf_counter()
    tokens = pixel_dino.tile_tokens(rgb)
    if tokens is None:
        st = pixel_dino.status()
        raise SystemExit(f"tile_tokens unavailable ({st['reason']}); "
                         "the DINOv2 weights or torch are missing")
    timing["dino_tiles_seconds"] = round(time.perf_counter() - t0, 2)
    n_tokens_total = sum(int(t.shape[0] * t.shape[1]) for t in tokens.values())
    print(f"dino tiles {len(tokens)}; tokens {n_tokens_total}")

    left, right = pixel_model.train_strips(h, w, split)
    ycond = cond.ravel().astype(np.int32)
    classes = pixel_model.CONDITION_CLASSES

    # 3. cross-strip validation: HGB only, SLIC 0 only, both directions,
    #    held-out-only IoU, and per-fold train-only DINO PCA (the frozen
    #    ablation of item E-9's protocol, review E-17-1 F1)
    t0 = time.perf_counter()
    results = {}
    for name, tr_m, va_m in (("left_to_right", left, right), ("right_to_left", right, left)):
        fold = cross_strip_fold(tokens, feats, rgb, tr_m, va_m, ycond, str(out), name)
        iou = fold["per_class"]
        results[name] = {
            "fit_seconds": fold["fit_seconds"],
            "train_px": fold["train_px"],
            "per_class": {str(k): v for k, v in iou.items()},
            "train_tokens": fold["train_tokens"],
            "pca_evr_top3": [round(float(v), 4) for v in fold["pca_evr"][:3]],
        }
        print(f"hgb {name}: fit {fold['fit_seconds']} s; mIoU {iou['mIoU']:.4f} "
              f"(" + ", ".join(f"c{c} {iou[c]:.3f}" for c in classes) + ")"
              f"; fold PCA on {fold['train_tokens']} tokens "
              f"(evr top3 {results[name]['pca_evr_top3']})")
    timing["cross_strip_seconds"] = round(time.perf_counter() - t0, 2)
    mean_miou = float(np.mean([results[n]["per_class"]["mIoU"]
                               for n in ("left_to_right", "right_to_left")]))
    print(f"cross-strip mean mIoU (SLIC 0, both directions, per-fold PCA): "
          f"{mean_miou:.4f}")

    # 4. the saved model's feature extractor: the all-TRAIN PCA (both
    #    strips), fitted separately from the folds and never overwritten
    #    by one
    t0 = time.perf_counter()
    t_tok = pixel_dino.train_tokens(tokens, left | right)
    pca_mean, pca_comp, pca_evr = pixel_dino.fit_pca(t_tok)
    dino_path = out / "dino.mmap"
    if not pixel_dino.compute_dino_channels(rgb, pca_mean, pca_comp, str(dino_path)):
        raise SystemExit("compute_dino_channels failed: torch or the weights went missing")
    dino = pixel_dino.read_dino(str(dino_path), (h, w))
    timing["dino_channels_seconds"] = round(time.perf_counter() - t0, 2)
    print(f"all-train PCA: {t_tok.shape[0]} of {n_tokens_total} tokens "
          f"(evr top3 {[round(float(v), 4) for v in pca_evr[:3]]})")

    # 5. refit on both strips (the proportional 200k cap) and save
    both_idx = np.flatnonzero((left | right).ravel())
    Xboth = _combined_rows(feats, dino, both_idx)
    yboth = ycond[(left | right).ravel()]
    nz = pixel_model.training_mask(yboth)
    Xboth = np.ascontiguousarray(Xboth[nz])
    yboth = yboth[nz]
    sel = pixel_model.stratified_subsample(yboth, pixel_model.MAX_PX_PER_FIT)
    t0 = time.perf_counter()
    clf = pixel_model.fit_model("hgb", Xboth[sel], yboth[sel])
    timing["refit_seconds"] = round(time.perf_counter() - t0, 2)
    default_dir = pixel_dino.dino_model_dir()
    models_dir = Path(args.models) if args.models else Path(default_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, models_dir / "model.joblib")
    spec = {
        "version": pixel_dino.DINO_VERSION,
        "features_version": pixel_features.FEATURES_VERSION,
        "algorithm": "hgb", "slic_size": 0,
        "n_features": pixel_dino.N_FEATURES,
        "feature_names": list(pixel_dino.FEATURE_NAMES),
        "classes": [int(c) for c in clf.classes_],
        "max_px_per_fit": pixel_model.MAX_PX_PER_FIT,
        "seed": pixel_model.SEED,
        "train_px": int(sel.size),
        "train_class_counts": {str(c): int((yboth == c).sum()) for c in classes},
        "cross_strip_mean_miou": mean_miou,
        "image": Path(args.image).name,
        "display": [int(h), int(w)],
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "selection": {"cross_strip": results},
        "dino": pixel_dino.dino_spec_block(pca_mean, pca_comp, pca_evr, t_tok.shape[0]),
    }
    (models_dir / "spec.json").write_text(json.dumps(spec, indent=2))
    print(f"saved {models_dir / 'model.joblib'} ({os.path.getsize(models_dir / 'model.joblib') / 1e6:.1f} MB)")

    # 6. full-frame prediction (row chunks) + preview
    t0 = time.perf_counter()
    pred_full = pixel_dino.predict_rows(clf, feats, dino)
    timing["predict_seconds"] = round(time.perf_counter() - t0, 2)
    Image.fromarray(pred_full.astype(np.uint8)).save(out / "pred_condition.png")
    names = pixel_model.CONTRACT_NAMES
    tints = pixel_model.CONTRACT_COLORS
    tint = rgb.astype(np.float32).copy()
    for c in classes:
        m = pred_full == c
        if m.any():
            tint[m] = 0.45 * rgb[m] + 0.55 * np.array(tints[c], np.float32)
    Image.fromarray(tint.astype(np.uint8)).save(out / "pred_condition_overlay.png")
    shares = {names[c]: round(float((pred_full == c).sum()) / (h * w) * 100.0, 2) for c in classes}
    shares["not predicted"] = round(float((pred_full == 0).sum()) / (h * w) * 100.0, 2)

    timing["total_seconds"] = round(time.perf_counter() - t_start, 2)
    metrics = {
        "image": Path(args.image).name,
        "display": [int(h), int(w)],
        "n_features": pixel_dino.N_FEATURES,
        "feature_names": list(pixel_dino.FEATURE_NAMES),
        "n_tiles": len(tokens),
        "train_tokens": int(t_tok.shape[0]),
        "explained_variance_ratio": [float(v) for v in pca_evr],
        "train": {"class_counts": {str(c): int((ycond == c).sum()) for c in range(5)},
                  "left_px": int(left.sum()), "right_px": int(right.sum()),
                  "nonzero_px": int((ycond > 0).sum()),
                  "max_px_per_fit": pixel_model.MAX_PX_PER_FIT},
        "cross_strip": results,
        "selection": {"algorithm": "hgb", "slic_size": 0,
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
