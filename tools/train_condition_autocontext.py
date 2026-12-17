"""Train the learned spatial auto-context meta-model and save it (item E-22).

    python tools/train_condition_autocontext.py --image <photo> --train /lab/benchmark/train \
        --runs /lab/runs/e22-condition-autocontext

One learned spatial-context replacement for E-20's centre-only
meta-classifier (the auto-context step, Tu and Bai DOI
10.1109/TPAMI.2009.203; Gadde et al., arXiv:1606.06437):

  1. Out-of-fold probabilities: REUSES tools/train_condition_fusion.py's
     verified oof_fold verbatim - each train strip gets the OPPOSITE
     strip's four-class probabilities from a base model fit on that
     strip only under the FROZEN HGB recipe (300 iters, lr 0.08, 31
     leaves, min_leaf 200, l2 1.0, seed 42, the proportional 200,000-
     pixel cap, the nonzero condition labels only), with the dino base's
     16 channels projected by a PCA fitted on THIS fold's train strip's
     tokens only (the review E-17-1 F1 protocol, carried over from
     E-20). No holdout pixel ever reaches a fit.
  2. The 24 meta-channels per held-out train-strip row (flaca.
     condition_autocontext.strip_oof_24): the eight OOF probability
     centre channels plus the Gaussian means of every channel at fixed
     sigma 8 and 24, each computed INDEPENDENTLY INSIDE the strip's own
     crop with OpenCV reflect101 borders - never across into the
     hidden holdout strips.
  3. The UNCHANGED E-20 meta recipe (class-balanced multinomial
     logistic, C=1, seed 42, max_iter 2000, flaca.
     condition_autocontext.fit_meta) on the 24 OOF rows of the two
     train strips, plus the nested cross-strip proxy in BOTH directions
     (a meta fit on one strip's 24 OOF rows, scored on the other
     strip's). The only evaluation; the hidden holdout is the decisive
     outer evaluation.
  4. Save FLACA_MODELS_DIR/condition-autocontext-v1/ (or --models): a
     SEPARATE model from condition-fusion-v1, which is never touched.
     The spec.json pins the sha256 of the existing all-TRAIN base
     models' model.joblib AND spec.json files (pixel-v1,
     pixel-dino-v1); at inference the report (the opt-in
     --autocontext-condition flag) runs those exact bases over the full
     frame, blurs the eight channels with the same reflect101 Gaussian,
     and cleans with the unchanged tau-2 cleanup.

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

from flaca import condition_autocontext as ca  # noqa: E402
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


def _load_fusion_trainer():
    """tools/train_condition_fusion.py as a module: its oof_fold is the
    verified E-20 out-of-fold protocol (opposite-strip frozen HGB fits,
    fold-specific train-only DINO PCA) that this trainer reuses
    verbatim, so the OOF protocol cannot drift from the one E-20
    validated."""
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_condition_fusion.py")
    spec = importlib.util.spec_from_file_location("train_condition_fusion_reuse", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


FUSION_TRAINER = _load_fusion_trainer()


def fit_and_validate(left24, right24, y_left, y_right):
    """The fixed meta-classifier on the UNION of both train strips' 24
    OOF rows (nonzero labels only), plus the nested cross-strip proxy:
    for each direction a meta fit on ONE strip's 24 OOF rows, scored on
    the OTHER strip's 24 OOF rows with the held-out-only IoU. The rows
    are per-strip, so scoring the validating strip's rows IS the
    held-out-only evaluation. No holdout pixel touches any fit or score
    here - that is the guarantee the item's tests pin. Returns
    (meta, nested per-class table)."""
    y_left = np.asarray(y_left).ravel()
    y_right = np.asarray(y_right).ravel()
    X = np.ascontiguousarray(np.concatenate((left24, right24)))
    y = np.concatenate((y_left, y_right))
    nz = pm.training_mask(y)
    meta = ca.fit_meta(X[nz], y[nz])
    nested = {}
    for name, (Xf, yf, Xv, yv) in (("left_to_right", (left24, y_left, right24, y_right)),
                                   ("right_to_left", (right24, y_right, left24, y_left))):
        yf = yf.astype(np.int32)
        yv = yv.astype(np.int32)
        nzf = pm.training_mask(yf)
        meta_v = ca.fit_meta(np.ascontiguousarray(Xf)[nzf], yf[nzf])
        pv = meta_v.predict_proba(np.ascontiguousarray(Xv))
        # the proba columns are ordered by THIS meta's own class order:
        # a fitting strip that lacks a class (e.g. [1, 3, 4]) would
        # mislabel the remaining columns through the fixed
        # META_CLASSES, corrupting the recorded proxy (review E-20-1 F3,
        # carried over)
        pred = np.asarray(meta_v.classes_, np.int32)[np.argmax(pv, axis=1)]
        # the validating strip's rows only: iou_per_class ignores its
        # zero-label (draft-edge) pixels
        nested[name] = pm.iou_per_class(pred, yv, classes=pm.CONDITION_CLASSES)
    return meta, nested


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True)
    ap.add_argument("--train", required=True, help="dir with condition.png and split.png (1200x1600)")
    ap.add_argument("--runs", required=True, help="where the mmaps, predictions and metrics.json go")
    ap.add_argument("--models", default=None,
                    help="model dir (default: FLACA_MODELS_DIR/condition-autocontext-v1)")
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

    # 2. the DINO tiles (raw tokens once; the PCA is fitted per fold below,
    #    inside the reused oof_fold)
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

    # 3. out-of-fold probabilities, both directions (the E-20 oof_fold,
    #    reused verbatim: opposite-strip frozen HGB fits + fold-specific
    #    train-only DINO PCA)
    t0 = time.perf_counter()
    oof8 = np.zeros((h * w, ca.CENTRE_CHANNELS), np.float32)
    results = {}
    for name, tr_m, va_m in (("left_to_right", left, right), ("right_to_left", right, left)):
        fold_oof, fold = FUSION_TRAINER.oof_fold(tokens, feats, rgb, tr_m, va_m, ycond,
                                                 str(out), name)
        va_idx = np.flatnonzero(va_m.ravel())
        oof8[va_idx] = fold_oof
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

    # 4. the 24 OOF rows per strip: centre + the strip-crop reflect101
    #    Gaussian means at sigma 8/24, independent of the holdout
    t0 = time.perf_counter()
    li = np.flatnonzero(left.ravel())
    ri = np.flatnonzero(right.ravel())
    left24 = ca.strip_oof_24(oof8[li], left)
    right24 = ca.strip_oof_24(oof8[ri], right)
    meta, nested = fit_and_validate(left24, right24, ycond[li], ycond[ri])
    timing["meta_seconds"] = round(time.perf_counter() - t0, 2)
    nested_out = {n: {str(k): v for k, v in m.items()} for n, m in nested.items()}
    mean_nested = float(np.mean([nested[n]["mIoU"] for n in nested]))
    print(f"nested cross-strip meta proxy (mean of both directions): {mean_nested:.4f} "
          + "; ".join(f"{n} {nested[n]['mIoU']:.4f}" for n in nested))

    # 5. save: the meta classifier + the spec pinning the existing bases
    union = left | right
    y_union = ycond[union.ravel()]
    nz_u = pm.training_mask(y_union)
    class_counts = {int(c): int((y_union[nz_u] == c).sum()) for c in ca.META_CLASSES}
    bases = {}
    for name, _ in ca.BASES:
        model_sha = cf.base_model_sha256(name)
        spec_sha = cf.base_spec_sha256(name)
        if model_sha is None:
            raise SystemExit(f"base model {name}/model.joblib is absent under "
                             "FLACA_MODELS_DIR - the auto-context pins the existing "
                             "all-TRAIN bases and cannot be trained without them")
        if spec_sha is None:
            raise SystemExit(f"base model {name}/spec.json is absent under "
                             "FLACA_MODELS_DIR - the auto-context pins the base spec "
                             "(the DINO base's PCA) as well as its model file")
        bases[name] = {"model_sha256": model_sha, "spec_sha256": spec_sha}
    default_dir = ca.autocontext_model_dir()
    models_dir = Path(args.models) if args.models else Path(default_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(meta, models_dir / "model.joblib")
    spec = ca.spec_block(bases, results, nested_out, int(nz_u.sum()), class_counts,
                         Path(args.image).name, (h, w))
    (models_dir / "spec.json").write_text(json.dumps(spec, indent=2))
    print(f"saved {models_dir / 'model.joblib'} "
          f"({os.path.getsize(models_dir / 'model.joblib') / 1e6:.2f} MB); "
          f"bases pinned: " + ", ".join(f"{n} {b['model_sha256'][:12]}..."
                                        for n, b in bases.items()))

    # 6. full-frame preview: the EXISTING all-TRAIN base models (loaded
    #    from FLACA_MODELS_DIR) over the full frame, the same reflect101
    #    Gaussian context, the meta and the unchanged tau-2 cleanup -
    #    exactly the report's --autocontext-condition inference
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
        if (list(np.asarray(clf_p.classes_).tolist()) != list(ca.META_CLASSES)
                or list(np.asarray(clf_d.classes_).tolist()) != list(ca.META_CLASSES)):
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
            p1 = pm.predict_proba_rows(clf_p, feats, list(ca.META_CLASSES))
            p2 = pd.predict_proba_rows(clf_d, feats, dino, list(ca.META_CLASSES))
            proba = ca.predict_proba_rows(meta, p1, p2)
            labels = topology.clean_layer(proba, list(ca.META_CLASSES),
                                          topology.TAU_CONDITION).astype(np.uint8)
            timing["preview_seconds"] = round(time.perf_counter() - t0, 2)
            Image.fromarray(labels).save(out / "pred_condition.png")
            names = pm.CONTRACT_NAMES
            tints = pm.CONTRACT_COLORS
            tint = rgb.astype(np.float32).copy()
            for c in ca.META_CLASSES:
                m = labels == c
                if m.any():
                    tint[m] = 0.45 * rgb[m] + 0.55 * np.array(tints[c], np.float32)
            Image.fromarray(tint.astype(np.uint8)).save(out / "pred_condition_overlay.png")
            shares = {names[c]: round(float((labels == c).sum()) / (h * w) * 100.0, 2)
                      for c in ca.META_CLASSES}
            shares["not predicted"] = round(float((labels == 0).sum()) / (h * w) * 100.0, 2)
            preview = {
                "skipped": None,
                "cleaned_components": [
                    topology.per_class_components(
                        np.array(list(ca.META_CLASSES), np.int32)[proba.argmax(axis=-1)]),
                    topology.per_class_components(labels)],
                "prediction_shares_pct": shares,
            }
            print(f"preview: shares {shares}; components "
                  f"{preview['cleaned_components']} in {timing['preview_seconds']} s")

    timing["total_seconds"] = round(time.perf_counter() - t_start, 2)
    metrics = {
        "image": Path(args.image).name,
        "display": [int(h), int(w)],
        "n_channels": ca.N_CHANNELS,
        "channel_names": list(ca.CHANNEL_NAMES),
        "context": ca.context_block(),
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
