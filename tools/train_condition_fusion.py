"""Train the condition fusion meta-model and save it (item E-20).

    python tools/train_condition_fusion.py --image <photo> --train /lab/benchmark/train \
        --runs /lab/runs/condition-fusion

Stacked generalization of the two existing condition models (sklearn's
recipe, https://scikit-learn.org/stable/modules/ensemble.html#
stacked-generalization):

  1. Out-of-fold probabilities. Each train strip supplies the OPPOSITE
     strip's four-class probabilities, from a base model fit on that
     strip only under the FROZEN HGB recipe (300 iters, lr 0.08, 31
     leaves, min_leaf 200, l2 1.0, seed 42, the proportional 200,000-
     pixel cap, the nonzero condition labels only - pixel_model.
     fit_model("hgb")). For the dino base the 16 streamed channels use
     a PCA fitted on THIS fold's train strip's tokens only (the review
     E-17-1 F1 protocol: the held-out strip's tokens must not shape the
     features the fold is scored on). No holdout pixel ever reaches a
     fit; the only evaluation is the nested cross-strip proxy below.
  2. One fixed class-balanced multinomial logistic meta-classifier
     (seed 42, C=1, max_iter 2000 - flaca.condition_fusion.fit_meta) on
     the eight OOF probability channels of the two train strips. The
     nested proxy scores a meta fit on ONE strip's OOF rows on the
     OTHER strip's OOF rows, both directions.
  3. Save FLACA_MODELS_DIR/condition-fusion-v1/ (or --models): the meta
     classifier plus a spec.json pinning the sha256 of the existing
     all-TRAIN base models' model.joblib AND spec.json files
     (pixel-v1, pixel-dino-v1) - the DINO base's PCA lives in its spec,
     so both files are pinned - at inference the report combines
     exactly those base models, cleaned with the unchanged tau-2
     cleanup and painted with the unchanged pixel-colour-v1 palette.

The base models are NOT retrained here: the OOF fits are fold-specific
copies of the frozen recipe, and the deployed bases stay the existing
all-TRAIN models (the spec pins them). The full-frame preview below
runs that exact inference (existing bases -> 8 channels -> meta ->
clean_layer) so the run archive already shows the report's labels.
Deterministic (fixed seeds; the DINO PCA uses svd_solver='full'); the
photo and the train masks stay in /lab.
"""
import argparse
import importlib.util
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

from flaca import condition_fusion as cf  # noqa: E402
from flaca import pixel_dino as pd  # noqa: E402
from flaca import pixel_features, pixel_model as pm  # noqa: E402
from flaca import topology  # noqa: E402
from flaca.io import load_picture, resize_rgb  # noqa: E402

DISPLAY_PX = 1600


def display_size(w, h):
    s = min(1.0, DISPLAY_PX / max(w, h))
    return int(round(w * s)), int(round(h * s))


def peak_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e6 if sys.platform == "darwin" else r / 1e3


def _load_dino_trainer():
    """tools/train_pixel_dino.py as a module: its fold_pca and
    _combined_rows are the frozen E-17 helpers this trainer reuses, so
    the fold protocol cannot drift from the one E-17 validated."""
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_pixel_dino.py")
    spec = importlib.util.spec_from_file_location("train_pixel_dino_reuse", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


DINO_TRAINER = _load_dino_trainer()


def _proba4(clf, X):
    """predict_proba as an (n, 4) float32 array with one column per
    cf.META_CLASSES id, in that order: a class the fold's model never
    saw gets its zero column (the base model's own class order maps
    into the fixed channel grid)."""
    X = np.asarray(X)
    out = np.zeros((X.shape[0], len(cf.META_CLASSES)), np.float32)
    if X.shape[0] == 0:
        return out
    p = clf.predict_proba(X)
    for j, c in enumerate(np.asarray(clf.classes_).tolist()):
        out[:, cf.META_CLASSES.index(int(c))] = p[:, j]
    return out


def oof_fold(tokens, feats, rgb, tr_m, va_m, ycond, runs_dir, name):
    """One cross-strip out-of-fold fold.

    Fits BOTH base models on the fold's train strip only (the frozen
    HGB recipe, seed 42, the proportional 200k cap, nonzero labels),
    with the dino base's 16 channels projected by a PCA fitted on this
    fold's train tokens only (review E-17-1 F1), and returns each
    model's four-class probabilities of the HELD-OUT strip's pixels:
    the OOF meta-features of that strip. Returns (oof (n_va, 8),
    metrics) where the metrics carry the base models' held-out-only
    per-class IoU, the fold PCA it used (so a test can verify the
    train-only fitting) and the fit sizes/timings.
    """
    tr_m = np.asarray(tr_m, bool)
    va_m = np.asarray(va_m, bool)
    h, w = feats.shape[:2]
    feats_r = np.ascontiguousarray(feats.reshape(h * w, -1))
    yc = np.asarray(ycond).ravel()
    tr_idx = np.flatnonzero(tr_m.ravel())
    va_idx = np.flatnonzero(va_m.ravel())
    ytr = yc[tr_m.ravel()]
    nz = pm.training_mask(ytr)
    sel = pm.stratified_subsample(ytr[nz], pm.MAX_PX_PER_FIT)
    yfit = ytr[nz][sel]

    # base 1: the 43-feature pixel-v1 recipe
    Xtr = np.ascontiguousarray(feats_r[tr_idx][nz][sel])
    t0 = time.perf_counter()
    clf_p = pm.fit_model("hgb", Xtr, yfit)
    fit_px_s = round(time.perf_counter() - t0, 2)
    p_va_p = _proba4(clf_p, np.ascontiguousarray(feats_r[va_idx]))

    # base 2: the 59-feature dino recipe, fold-only DINO PCA
    mean, comp, evr, n_tok = DINO_TRAINER.fold_pca(tokens, tr_m)
    dino_path = os.path.join(runs_dir, f"dino_{name}.mmap")
    if not pd.compute_dino_channels(rgb, mean, comp, dino_path):
        raise SystemExit("compute_dino_channels failed: torch or the weights went missing")
    dino = pd.read_dino(dino_path, (h, w))
    Xtr59 = np.ascontiguousarray(DINO_TRAINER._combined_rows(feats, dino, tr_idx)[nz][sel])
    t0 = time.perf_counter()
    clf_d = pm.fit_model("hgb", Xtr59, yfit)
    fit_dn_s = round(time.perf_counter() - t0, 2)
    p_va_d = _proba4(clf_d, DINO_TRAINER._combined_rows(feats, dino, va_idx))

    oof = np.zeros((va_idx.size, cf.N_CHANNELS), np.float32)
    oof[:, :4] = p_va_p
    oof[:, 4:] = p_va_d

    # the base models' held-out-only per-class IoU (the record, not a
    # selection: the bases are frozen, there is nothing to choose)
    metrics = {}
    for key, p_va in (("pixel", p_va_p), ("dino", p_va_d)):
        pred = np.zeros(h * w, np.int32)
        pred[va_idx] = np.array(cf.META_CLASSES, np.int32)[np.argmax(p_va, axis=1)]
        metrics[key] = pm.validation_iou(pred, yc, va_m, classes=pm.CONDITION_CLASSES)
    metrics.update({
        "fit_seconds": {"pixel": fit_px_s, "dino": fit_dn_s},
        "train_px": int(sel.size),
        "held_out_px": int(va_idx.size),
        "train_tokens": n_tok,
        "pca_mean": mean, "pca_comp": comp, "pca_evr": evr,
    })
    return oof, metrics


def fit_and_validate(oof, tr_idx_left, tr_idx_right, ycond, n_frame):
    """The fixed meta-classifier on the UNION of both train strips' OOF
    rows (nonzero labels only), plus the nested cross-strip proxy: for
    each direction a meta fit on ONE strip's OOF rows, scored on the
    OTHER strip's OOF rows with the held-out-only IoU. No holdout pixel
    touches any fit or score here - that is the guarantee the item's
    tests pin. Returns (meta, nested per-class table)."""
    yc = np.asarray(ycond).ravel()
    tr_idx = np.sort(np.concatenate([np.asarray(tr_idx_left), np.asarray(tr_idx_right)]))
    y = yc[tr_idx]
    nz = pm.training_mask(y)
    meta = cf.fit_meta(oof[tr_idx][nz], y[nz])
    nested = {}
    for name, fit_idx, va_idx in (("left_to_right", tr_idx_left, tr_idx_right),
                                  ("right_to_left", tr_idx_right, tr_idx_left)):
        yf = yc[fit_idx]
        nzf = pm.training_mask(yf)
        meta_v = cf.fit_meta(oof[fit_idx][nzf], yf[nzf])
        pred = np.zeros(n_frame, np.int32)
        pv = meta_v.predict_proba(oof[va_idx])
        # the proba columns are ordered by THIS meta's own class order:
        # a fitting strip that lacks a class (e.g. [1, 3, 4]) would
        # mislabel the remaining columns through the fixed
        # META_CLASSES, corrupting the recorded proxy (review E-20-1 F3)
        pred[va_idx] = np.asarray(meta_v.classes_, np.int32)[np.argmax(pv, axis=1)]
        # validation_iou takes a BOOL mask (its astype(bool) on an index
        # array would select every nonzero flat index, not the strip)
        va_m = np.zeros(n_frame, bool)
        va_m[va_idx] = True
        nested[name] = pm.validation_iou(pred, yc, va_m, classes=pm.CONDITION_CLASSES)
    return meta, nested


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True)
    ap.add_argument("--train", required=True, help="dir with condition.png and split.png (1200x1600)")
    ap.add_argument("--runs", required=True, help="where the mmaps, predictions and metrics.json go")
    ap.add_argument("--models", default=None, help="model dir (default: FLACA_MODELS_DIR/condition-fusion-v1)")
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

    # 2. the DINO tiles (raw tokens once; the PCA is fitted per fold below)
    t0 = time.perf_counter()
    tokens = pd.tile_tokens(rgb)
    if tokens is None:
        st = pd.status()
        raise SystemExit(f"tile_tokens unavailable ({st['reason']}); "
                         "the DINOv2 weights or torch are missing")
    timing["dino_tiles_seconds"] = round(time.perf_counter() - t0, 2)
    print(f"dino tiles {len(tokens)}")

    left, right = pm.train_strips(h, w, split)
    ycond = cond.ravel().astype(np.int32)

    # 3. out-of-fold probabilities, both directions
    t0 = time.perf_counter()
    oof = np.zeros((h * w, cf.N_CHANNELS), np.float32)
    results = {}
    for name, tr_m, va_m in (("left_to_right", left, right), ("right_to_left", right, left)):
        fold_oof, fold = oof_fold(tokens, feats, rgb, tr_m, va_m, ycond, str(out), name)
        va_idx = np.flatnonzero(va_m.ravel())
        oof[va_idx] = fold_oof
        results[name] = {
            "base_pixel_per_class": {str(k): v for k, v in fold["pixel"].items()},
            "base_dino_per_class": {str(k): v for k, v in fold["dino"].items()},
            "fit_seconds": fold["fit_seconds"],
            "train_px": fold["train_px"],
            "held_out_px": fold["held_out_px"],
            "train_tokens": fold["train_tokens"],
            "pca_evr_top3": [round(float(v), 4) for v in fold["pca_evr"][:3]],
        }
        print(f"OOF {name}: pixel base mIoU {fold['pixel']['mIoU']:.4f} "
              f"(fit {fold['fit_seconds']['pixel']} s, {fold['train_px']} px); "
              f"dino base mIoU {fold['dino']['mIoU']:.4f} "
              f"(fit {fold['fit_seconds']['dino']} s, PCA on {fold['train_tokens']} tokens)")
    timing["oof_seconds"] = round(time.perf_counter() - t0, 2)

    # 4. the fixed meta-classifier on the union + the nested proxy
    t0 = time.perf_counter()
    li = np.flatnonzero(left.ravel())
    ri = np.flatnonzero(right.ravel())
    meta, nested = fit_and_validate(oof, li, ri, ycond, h * w)
    timing["meta_seconds"] = round(time.perf_counter() - t0, 2)
    nested_out = {n: {str(k): v for k, v in m.items()} for n, m in nested.items()}
    mean_nested = float(np.mean([nested[n]["mIoU"] for n in nested]))
    print(f"nested cross-strip meta proxy (mean of both directions): {mean_nested:.4f} "
          + "; ".join(f"{n} {nested[n]['mIoU']:.4f}" for n in nested))

    # 5. save: the meta classifier + the spec pinning the existing bases
    union = left | right
    y_union = ycond[union.ravel()]
    nz_u = pm.training_mask(y_union)
    class_counts = {int(c): int((y_union[nz_u] == c).sum()) for c in cf.META_CLASSES}
    bases = {}
    for name, _ in cf.BASES:
        model_sha = cf.base_model_sha256(name)
        spec_sha = cf.base_spec_sha256(name)
        if model_sha is None:
            raise SystemExit(f"base model {name}/model.joblib is absent under "
                             "FLACA_MODELS_DIR - the fusion pins the existing "
                             "all-TRAIN bases and cannot be trained without them")
        if spec_sha is None:
            raise SystemExit(f"base model {name}/spec.json is absent under "
                             "FLACA_MODELS_DIR - the fusion pins the base spec "
                             "(the DINO base's PCA) as well as its model file")
        bases[name] = {"model_sha256": model_sha, "spec_sha256": spec_sha}
    default_dir = cf.fusion_model_dir()
    models_dir = Path(args.models) if args.models else Path(default_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(meta, models_dir / "model.joblib")
    spec = cf.spec_block(bases, results, nested_out, int(nz_u.sum()), class_counts,
                         Path(args.image).name, (h, w))
    (models_dir / "spec.json").write_text(json.dumps(spec, indent=2))
    print(f"saved {models_dir / 'model.joblib'} "
          f"({os.path.getsize(models_dir / 'model.joblib') / 1e6:.2f} MB); "
          f"bases pinned: " + ", ".join(f"{n} {b['model_sha256'][:12]}..."
                                        for n, b in bases.items()))

    # 6. full-frame preview: the EXISTING all-TRAIN base models (loaded
    #    from FLACA_MODELS_DIR) through the meta and the unchanged tau-2
    #    cleanup - exactly the report's --fusion-condition inference
    preview = {"skipped": None}
    cond_loaded = pm.load()
    dino_loaded = pd.dino_load()
    if cond_loaded is None or dino_loaded is None:
        preview["skipped"] = ("a base model is absent or stale under "
                              "FLACA_MODELS_DIR; the report will fall back")
        print("preview skipped: " + preview["skipped"])
    else:
        clf_p, _ = cond_loaded
        clf_d, dspec = dino_loaded
        if (list(np.asarray(clf_p.classes_).tolist()) != list(cf.META_CLASSES)
                or list(np.asarray(clf_d.classes_).tolist()) != list(cf.META_CLASSES)):
            preview["skipped"] = "a base model's classes are not 1-4 in order"
            print("preview skipped: " + preview["skipped"])
        else:
            t0 = time.perf_counter()
            d = dspec["dino"]
            dino_path = out / "dino.mmap"
            if not pd.compute_dino_channels(
                    rgb, np.asarray(d["pca_mean"], np.float64),
                    np.asarray(d["pca_components"], np.float64), str(dino_path)):
                raise SystemExit("compute_dino_channels failed in the preview")
            dino = pd.read_dino(str(dino_path), (h, w))
            p1 = pm.predict_proba_rows(clf_p, feats, list(cf.META_CLASSES))
            p2 = pd.predict_proba_rows(clf_d, feats, dino, list(cf.META_CLASSES))
            proba = cf.predict_proba_rows(meta, p1, p2)
            labels = topology.clean_layer(proba, list(cf.META_CLASSES),
                                          topology.TAU_CONDITION).astype(np.uint8)
            timing["preview_seconds"] = round(time.perf_counter() - t0, 2)
            Image.fromarray(labels).save(out / "pred_condition.png")
            names = pm.CONTRACT_NAMES
            tints = pm.CONTRACT_COLORS
            tint = rgb.astype(np.float32).copy()
            for c in cf.META_CLASSES:
                m = labels == c
                if m.any():
                    tint[m] = 0.45 * rgb[m] + 0.55 * np.array(tints[c], np.float32)
            Image.fromarray(tint.astype(np.uint8)).save(out / "pred_condition_overlay.png")
            shares = {names[c]: round(float((labels == c).sum()) / (h * w) * 100.0, 2)
                      for c in cf.META_CLASSES}
            shares["not predicted"] = round(float((labels == 0).sum()) / (h * w) * 100.0, 2)
            preview = {
                "skipped": None,
                "cleaned_components": [
                    topology.per_class_components(
                        np.array(list(cf.META_CLASSES), np.int32)[proba.argmax(axis=-1)]),
                    topology.per_class_components(labels)],
                "prediction_shares_pct": shares,
            }
            print(f"preview: shares {shares}; components "
                  f"{preview['cleaned_components']} in {timing['preview_seconds']} s")

    timing["total_seconds"] = round(time.perf_counter() - t_start, 2)
    metrics = {
        "image": Path(args.image).name,
        "display": [int(h), int(w)],
        "n_channels": cf.N_CHANNELS,
        "channel_names": list(cf.CHANNEL_NAMES),
        "meta": cf.meta_spec_block(),
        "bases": {n: dict(b) for n, b in bases.items()},
        "train": {"left_px": int(left.sum()), "right_px": int(right.sum()),
                  "oof_rows": int(nz_u.sum()),
                  "class_counts": {str(c): int(v) for c, v in class_counts.items()},
                  "max_px_per_fit": pm.MAX_PX_PER_FIT},
        "oof_folds": results,
        "nested_cross_strip": nested_out,
        "nested_cross_strip_mean_miou": mean_nested,
        "preview": preview,
        "timing_seconds": timing,
        "peak_memory_mb": round(peak_mb(), 0),
        "models_dir": str(models_dir),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({"nested_cross_strip_mean_miou": mean_nested, "timing": timing,
                      "peak_memory_mb": metrics["peak_memory_mb"]}))


if __name__ == "__main__":
    main()
