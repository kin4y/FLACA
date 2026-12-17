"""DINOv2 feature probe on the benchmark photo.

    python tools/dinov2_probe.py [--image /lab/benchmark/wall_benchmark.jpeg]
                                 [--out /lab/runs/dinov2_probe]

Extracts flaca.features patch features (518 px and 224 px), runs k-means
(k = 8..12, fixed seed) on the tokens, and writes into --out:
  00_photo.jpg         the photo, about 1600 px
  k{K}_map.jpg         the k=K cluster map
  k{K}_overlay.jpg     the k=K clusters tinted over the photo
  k{K}_224_map.jpg     the same at 224 px input (the size comparison)
  stats.csv            per cluster: share, largest component, components, L* and edge statistics
  metrics.json         timings, per-k coherence, the 224-vs-518 comparison, the strip checks

The photo stays in /lab and is never written outside --out.
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("FLACA_MODELS_DIR", "/lab/models")

import cv2  # noqa: E402
import matplotlib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from scipy.ndimage import label  # noqa: E402

from flaca import features  # noqa: E402
from flaca.io import load_picture, resize_rgb  # noqa: E402

matplotlib.use("Agg")

DISPLAY_PX = 1600
SEED = 42
CONNECT4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.int32)
TOP_FRAC, BOTTOM_FRAC = 0.15, 0.75  # the strips the done-when looks at


def display_size(w, h):
    s = min(1.0, DISPLAY_PX / max(w, h))
    return int(round(w * s)), int(round(h * s))


def cluster_colors(k):
    cmap = plt.get_cmap("tab20")
    return cmap(np.arange(k) / k, bytes=True)[:, :3].astype(np.uint8)


def cluster_stats(mask, lab, edge):
    """Share, spatial coherence and texture of one cluster in photo pixels."""
    n = int(mask.sum())
    if n == 0:
        return {"pixels": 0}
    comp, _ = label(mask, structure=CONNECT4)
    sizes = np.bincount(comp[mask])[1:]
    return {
        "pixels": n,
        "share_pct": round(n / mask.size * 100, 2),
        "components": int(sizes.size),
        "largest_cc_pct": round(sizes.max() / n * 100, 1),
        "centroid_y": round(float(np.nonzero(mask)[0].mean() / mask.shape[0]), 3),
        "mean_L": round(float(lab[mask].mean()), 1),
        "std_L": round(float(lab[mask].std()), 1),
        "mean_edge": round(float(edge[mask].mean()), 1),
    }


def strip_check(labels_img, frac, side):
    """The meaningful cluster that lives in the top/bottom strip: how much of it
    sits inside the strip (done-when: covers it), and is it one coherent piece?"""
    h, w = labels_img.shape
    yy = np.arange(h)[:, None] / h
    in_strip = np.broadcast_to(yy < frac if side == "top" else yy > frac, (h, w))
    totals = np.bincount(labels_img.ravel(), minlength=labels_img.max() + 1)
    inside = np.bincount(labels_img[in_strip].ravel(), minlength=labels_img.max() + 1)
    meaningful = totals >= 0.02 * labels_img.size
    c = int(np.argmax(np.where(meaningful, inside / np.maximum(totals, 1), 0)))
    mask = (labels_img == c)
    comp, _ = label(mask, structure=CONNECT4)
    sizes = np.bincount(comp[mask])[1:]
    cc = float(sizes.max()) / mask.sum() * 100 if sizes.size else 0.0
    in_pct = float(inside[c]) / max(int(totals[c]), 1) * 100
    return {"cluster": c, "share_pct": round(totals[c] / labels_img.size * 100, 2),
            "in_strip_pct": round(in_pct, 1),
            "strip_pixels_pct": round(inside[c] / in_strip.sum() * 100, 1),
            "largest_cc_pct": round(cc, 1),
            "meets": bool(in_pct >= 50 and cc > 80)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", default="/lab/benchmark/wall_benchmark.jpeg")
    ap.add_argument("--out", default="/lab/runs/dinov2_probe")
    ap.add_argument("--ks", type=int, nargs="+", default=[8, 9, 10, 11, 12])
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    st = features.status()
    if not st["available"]:
        print(json.dumps({"error": st["reason"]}))
        sys.exit(1)

    pic = load_picture(args.image)
    W, H = pic.size
    dw, dh = display_size(W, H)
    rgb = resize_rgb(pic.rgb, (dw, dh), pic.alpha)
    cv2.imwrite(str(out / "00_photo.jpg"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])

    # 518 px: the main features and the k sweep
    t0 = time.perf_counter()
    feat = features.patch_features(rgb, size=518)
    f518 = time.perf_counter() - t0
    if feat is None:
        print(json.dumps({"error": features.status()["reason"]}))
        sys.exit(1)
    toks = feat.reshape(-1, feat.shape[-1])

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    sx = cv2.Sobel(lab, cv2.CV_32F, 1, 0, ksize=3)
    sy = cv2.Sobel(lab, cv2.CV_32F, 0, 1, ksize=3)
    edge = np.hypot(sx, sy).astype(np.float32)

    from sklearn.cluster import KMeans
    per_k = {}
    rows = []
    t0 = time.perf_counter()
    for k in args.ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED)
        lab_grid = km.fit_predict(toks).reshape(feat.shape[:2]).astype(np.uint8)
        labels_img = cv2.resize(lab_grid, (dw, dh), interpolation=cv2.INTER_NEAREST)
        colors = cluster_colors(k)
        cmap_img = colors[labels_img]
        cv2.imwrite(str(out / f"k{k}_map.jpg"), cv2.cvtColor(cmap_img, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
        overlay = (0.45 * rgb.astype(np.float32) + 0.55 * cmap_img.astype(np.float32)).astype(np.uint8)
        cv2.imwrite(str(out / f"k{k}_overlay.jpg"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
        cc = []
        for c in range(k):
            mask = labels_img == c
            s = cluster_stats(mask, lab, edge)
            cc.append(s["largest_cc_pct"] if s.get("pixels") else 0.0)
            rows.append({"k": k, "cluster": c, **s})
        per_k[k] = {"mean_largest_cc_pct": round(float(np.mean([v or 0 for v in cc])), 1),
                    "top": strip_check(labels_img, TOP_FRAC, "top"),
                    "bottom": strip_check(labels_img, BOTTOM_FRAC, "bottom")}
    kmeans_s = time.perf_counter() - t0

    # 224 px: the size comparison, using the k closest to 10 from the sweep
    main_k = 10 if 10 in per_k else args.ks[-1]
    t0 = time.perf_counter()
    feat224 = features.patch_features(rgb, size=224)
    f224 = time.perf_counter() - t0
    if feat224 is not None:
        km = KMeans(n_clusters=main_k, n_init=10, random_state=SEED)
        lab_grid = km.fit_predict(feat224.reshape(-1, feat224.shape[-1])).reshape(feat224.shape[:2]).astype(np.uint8)
        labels224 = cv2.resize(lab_grid, (dw, dh), interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(str(out / f"k{main_k}_224_map.jpg"),
                    cv2.cvtColor(cluster_colors(main_k)[labels224], cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
        cc224 = [cluster_stats(labels224 == c, lab, edge)["largest_cc_pct"] for c in range(main_k)]
        size_cmp = {
            f"{main_k}@518": {"tokens": int(feat.size / feat.shape[-1]), "forward_s": round(f518, 2),
                              "mean_largest_cc_pct": per_k[main_k]["mean_largest_cc_pct"],
                              "top": per_k[main_k]["top"], "bottom": per_k[main_k]["bottom"]},
            f"{main_k}@224": {"tokens": int(feat224.size / feat224.shape[-1]), "forward_s": round(f224, 2),
                              "mean_largest_cc_pct": round(float(np.mean(cc224)), 1),
                              "top": strip_check(labels224, TOP_FRAC, "top"),
                              "bottom": strip_check(labels224, BOTTOM_FRAC, "bottom")},
        }
    else:
        size_cmp = {"224": {"error": features.status()["reason"]}}

    with open(out / "stats.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["k", "cluster", "pixels", "share_pct", "components", "largest_cc_pct",
                                          "centroid_y", "mean_L", "std_L", "mean_edge"])
        w.writeheader()
        w.writerows(rows)

    total = time.perf_counter() - t_start
    metrics = {
        "image": Path(args.image).name,
        "photo": [W, H], "display": [dw, dh],
        "model": features.MODEL_NAME,
        "weights_sha256": features.WEIGHTS_SHA256,
        "seed": SEED,
        "forward_s_518": round(f518, 2), "forward_s_224": round(f224, 2),
        "kmeans_s": round(kmeans_s, 2), "total_s": round(total, 2),
        "k": per_k,
        "size_comparison": size_cmp,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({"total_s": round(total, 1), "forward_s_518": round(f518, 1),
                      "out": str(out)}, indent=None))


if __name__ == "__main__":
    main()
