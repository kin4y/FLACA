"""Scores a trained model on the held-out test images and writes a report.

    python -m damage_model.evaluate --name condition_v1

Writes models/<name>/report.md (scores per class, overall and per material) and example images
(photo | ground truth | prediction) to models/<name>/examples/.
"""
import argparse
import json
from collections import defaultdict

import numpy as np
from PIL import Image

from .config import CLASSES, IGNORE
from .datasets import available, iter_all
from .features import resize_labels
from .model import classify, colorize, load, model_dir

K = len(CLASSES)


def scores(cm):
    """Per class IoU, precision and recall from a confusion matrix (rows = truth, columns = prediction)."""
    tp = np.diag(cm).astype(float)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"iou": tp / (tp + fp + fn), "precision": tp / (tp + fp), "recall": tp / (tp + fn),
                "support": cm.sum(1)}


def table(cm, title):
    s = scores(cm)
    lines = [f"### {title}", "", "| class | IoU | precision | recall | pixels in truth |", "|---|---:|---:|---:|---:|"]
    for i, c in enumerate(CLASSES):
        f = lambda v: "–" if np.isnan(v) else f"{v:.2f}"
        lines.append(f"| {c} | {f(s['iou'][i])} | {f(s['precision'][i])} | {f(s['recall'][i])} | {int(s['support'][i]):,} |")
    damage = [i for i in range(K) if CLASSES[i] != "intact" and s["support"][i] > 0]
    if damage:
        lines += ["", f"Mean IoU over damage classes: **{np.nanmean(s['iou'][damage]):.2f}**"]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="condition_v1")
    ap.add_argument("--examples", type=int, default=12, help="example images to save")
    args = ap.parse_args()

    forest, info = load(args.name)
    out = model_dir(args.name)
    (out / "examples").mkdir(exist_ok=True)
    total = np.zeros((K, K), np.int64)
    per_material = defaultdict(lambda: np.zeros((K, K), np.int64))
    n = 0
    for meta, rgb, labels in iter_all(available(), split="test"):
        pred, small = classify(forest, rgb)
        truth = resize_labels(labels, (small.shape[1], small.shape[0]))
        keep = truth != IGNORE
        if not keep.any():
            continue
        cm = np.bincount(truth[keep].astype(np.int64) * K + pred[keep], minlength=K * K).reshape(K, K)
        total += cm
        per_material[meta["material"]] += cm
        n += 1
        s = scores(cm)
        print(f"  [{n}] {meta['dataset']}/{meta['id']} ({meta['material']}): "
              + ", ".join(f"{CLASSES[i]} IoU {s['iou'][i]:.2f}" for i in range(K) if s["support"][i]), flush=True)
        if n <= args.examples:
            gt = colorize(np.where(keep, truth, 0))
            gt[~keep] = (128, 128, 128)
            Image.fromarray(np.hstack([small, gt, colorize(pred)])).save(
                out / "examples" / f"{meta['dataset']}__{meta['id']}.jpg", quality=88)

    report = [f"# {args.name}: evaluation on {n} held-out images", "",
              "Example images in examples/: photo | truth | prediction; black = intact, yellow = loss, "
              "red = crack, blue = stain, grey = ignored (not scored).", "",
              table(total, "All test images")]
    for mat, cm in sorted(per_material.items(), key=lambda t: -t[1].sum()):
        report.append(table(cm, mat))
    report.append("Trained on: " + json.dumps(info["materials"]))
    (out / "report.md").write_text("\n".join(report))
    print("\n" + table(total, "All test images"))
    print(f"Report: {out / 'report.md'}")


if __name__ == "__main__":
    main()
