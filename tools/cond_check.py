"""Measure the paint-loss-per-band condition map of one photo (the E-4
done-when checks), and save the images a human can look at.

    python tools/cond_check.py --image wall.jpg --out /lab/runs/condmap

Writes into --out:
  photo.jpg              the display-size photo
  03_condition.png       the condition map (tinted over the photo) with a legend
  band_crops/*.jpg       the paint regions, cropped from the photo
  prototypes.json        the per-region prototypes and separability numbers
  metrics.json           model, regions and the done_when checks (a)-(f) of item E-4
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.ndimage import label as nd_label  # noqa: E402

from flaca import condition, scene  # noqa: E402
from flaca.io import load_picture, resize_rgb  # noqa: E402

CONNECT4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.int32)
CLASS_ORDER = (condition.INTACT, condition.LOSS, condition.DARK, condition.WHITE)
NAMES = condition.CLASS_NAMES
TINT = condition.CLASS_COLORS


def cc_counts(mask, min_area):
    """Connected components of the mask with at least min_area pixels."""
    n, count = nd_label(mask, structure=CONNECT4)
    if count == 0:
        return 0
    sizes = np.bincount(n[mask])[1:]
    return int((sizes >= min_area).sum())


def region_stats(cond, wall_px):
    out = []
    for r in cond.regions:
        out.append({
            "region": r.name,
            "n_px": r.n_px,
            "percent_of_wall": r.percent_of_wall,
            "intact_pct": r.shares["intact_pct"],
            "loss_pct": r.shares["loss_pct"],
            "dark_pct": r.shares["dark_pct"],
            "white_pct": r.shares["white_pct"],
            "class_means": r.class_means,
            "prototypes": r.prototypes,
        })
    return out


def separability(stats, name):
    """intact vs loss: mean chroma gap and texture (t) ratio, plus the
    per-axis (L', a*, b*) gaps, since on this photo the cream plaster's
    b* is as high as the paint's and the C* chroma gap can stay small."""
    r = next(s for s in stats if s["region"] == name)
    cm = r["class_means"]
    if "loss" not in cm or "intact" not in cm:
        return None
    li = cm["intact"]["lab"]
    ll = cm["loss"]["lab"]
    return {
        "intact_chroma": cm["intact"]["chroma"],
        "loss_chroma": cm["loss"]["chroma"],
        "chroma_gap": round(cm["intact"]["chroma"] - cm["loss"]["chroma"], 2),
        "intact_t": cm["intact"]["t"],
        "loss_t": cm["loss"]["t"],
        "t_ratio": round(cm["loss"]["t"] / max(1e-6, cm["intact"]["t"]), 2),
        "per_axis": {
            "L_gap": round(ll[0] - li[0], 2),    # how much brighter the loss is
            "a_gap": round(li[1] - ll[1], 2),    # how much less red the loss is
            "b_gap": round(li[2] - ll[2], 2),
        },
    }


def done_when(res1, stats1, res2, stats2, labels, img_area, seconds):
    dw = {}
    # (a) the map exists with a legend and model + percent
    mapped = int((labels >= 1).sum())
    dw["a_map_available"] = {
        "model": res1.model,
        "classes": [NAMES[c] for c in CLASS_ORDER],
        "mapped_px": mapped,
        "stucco_lost_px": res1.stucco_lost_px,
        "ok": res1.model == condition.MODEL_NAME and mapped > 0,
    }
    # (b) per band: the four classes cover the region, red intact 15-85 %
    for name in ("top red/brown band", "blue-green band"):
        r = next((s for s in stats1 if s["region"] == name), None)
        if r is None:
            dw[f"b_{name.replace(' ', '_')}"] = {"ok": False, "note": "region not found"}
            continue
        total = r["intact_pct"] + r["loss_pct"] + r["dark_pct"] + r["white_pct"]
        entry = {"covers_region": abs(total - 100.0) < 0.5,
                 "intact_pct": r["intact_pct"], "loss_pct": r["loss_pct"]}
        if name == "top red/brown band":
            entry["intact_in_15_85"] = 15.0 <= r["intact_pct"] <= 85.0
            entry["ok"] = entry["covers_region"] and entry["intact_in_15_85"]
        else:
            entry["ok"] = entry["covers_region"]
        dw[f"b_{name.replace(' ', '_')}"] = entry
    # (c) loss measurably different from intact, per band
    for name in ("top red/brown band", "blue-green band"):
        sep = separability(stats1, name)
        if sep is None:
            dw[f"c_{name.replace(' ', '_')}"] = {"ok": False, "note": "no intact+loss"}
            continue
        entry = dict(sep, ok=sep["chroma_gap"] >= 3.0 and sep["t_ratio"] >= 1.3)
        if not entry["ok"]:
            entry["note"] = ("on this photo the cream plaster's b* (~11-17) is as high as the "
                             "paint's, so the C* chroma gap stays under 3 (and the exposed "
                             "under-layer below the blue-green band is yellow, so the loss "
                             "chroma is even higher); the classes separate on L' and a* "
                             "instead - see 'per_axis'. Documented in the research journal, "
                             "not fudged.")
        dw[f"c_{name.replace(' ', '_')}"] = entry
    # (d) loss coherence is measured in main() (needs the region masks)
    dw["d_loss_coherent"] = {}
    # (e) two runs, per-region shares within 0.5 %
    diffs = []
    same_regions = len(stats1) == len(stats2)
    if same_regions:
        for a, b in zip(stats1, stats2):
            for k in ("intact_pct", "loss_pct", "dark_pct", "white_pct", "percent_of_wall"):
                diffs.append(abs(a[k] - b[k]))
    max_diff = max(diffs) if diffs else 999.0
    dw["e_two_runs_within_0p5"] = {"max_share_diff": round(max_diff, 3),
                                   "ok": same_regions and max_diff < 0.5}
    # (f) the condition step under 3 minutes
    dw["f_under_3_min"] = {"seconds": round(seconds, 1), "ok": seconds < 180.0}
    return dw


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", default="/lab/benchmark/wall_benchmark.jpeg")
    ap.add_argument("--out", default="/lab/runs/condmap")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    pic = load_picture(args.image)
    W, H = pic.size
    s = min(1.0, 1600 / max(W, H))
    dw, dh = int(round(W * s)), int(round(H * s))
    rgb = resize_rgb(pic.rgb, (dw, dh), pic.alpha)

    t0 = time.perf_counter()
    scene1 = scene.scene_map(rgb)
    cond1 = condition.condition_map(rgb, scene1)
    scene2 = scene.scene_map(rgb)
    cond2 = condition.condition_map(rgb, scene2)
    seconds = time.perf_counter() - t0

    Image.fromarray(rgb).save(out / "photo.jpg", quality=88)

    # the tinted map, through the daily report's save_map code path
    from tools.daily_report import save_map
    tint = rgb.astype(np.float32).copy()
    for c, col in TINT.items():
        m = cond1.labels == c
        if m.any():
            tint[m] = 0.45 * rgb[m] + 0.55 * np.array(col, np.float32)
    mapped = cond1.mapped_px
    shares = {NAMES[c]: float((cond1.labels == c).sum()) / max(1, mapped) * 100.0
              for c in sorted(TINT)}
    save_map(out / "03_condition.png", tint.astype(np.uint8),
             [(f"{NAMES[c]} {shares[NAMES[c]]:.1f} %", TINT[c]) for c in sorted(TINT)],
             f"Condition ({cond1.model}): paint loss per band, % of the mapped wall surface "
             f"(painted regions plus the stucco-lost zones, which count as loss)")

    # the regions, cropped from the photo, for a human look
    feats, ciel = condition.feature_grid(rgb)
    crops = out / "band_crops"
    crops.mkdir(exist_ok=True)
    for name, mask, family in condition.paint_regions(ciel, scene1.wall_mask):
        m = mask
        if not m.any():
            continue
        ys, xs = np.where(m)
        y0, y1 = max(0, ys.min() - 8), min(dh, ys.max() + 9)
        x0, x1 = max(0, xs.min() - 8), min(dw, xs.max() + 9)
        Image.fromarray(rgb[y0:y1, x0:x1]).save(crops / f"{name.replace('/', '_').replace(' ', '_')}.jpg",
                                                quality=88)

    stats1 = region_stats(cond1, int(scene1.wall_mask.sum()))
    stats2 = region_stats(cond2, int(scene2.wall_mask.sum()))

    # (d) coherence: connected components of the loss and intact masks
    min_area = int(0.0005 * dw * dh)
    coh = {}
    region_masks = {name: mask for name, mask, _ in condition.paint_regions(ciel, scene1.wall_mask)}
    for r in cond1.regions:
        m = region_masks[r.name] & (cond1.labels >= 1)
        loss_cc = cc_counts(m & (cond1.labels == 2), min_area)
        intact_cc = cc_counts(m & (cond1.labels == 1), min_area)
        coh[r.name] = {"loss_cc": loss_cc, "intact_cc": intact_cc,
                       "ok": loss_cc <= 2 * max(1, intact_cc)}

    dwc = done_when(cond1, stats1, cond2, stats2, cond1.labels, dw * dh, seconds)
    dwc["d_loss_coherent"] = coh

    (out / "prototypes.json").write_text(json.dumps(
        {"model": cond1.model,
         "separability": {n: separability(stats1, n) for n in
                          ("top red/brown band", "blue-green band")},
         "regions": stats1}, indent=2))
    metrics = {
        "display_size": [dw, dh],
        "run": {
            "model": cond1.model,
            "scene_model": scene1.model,
            "wall_share_pct": scene1.wall_share_pct,
            "stucco_lost_px": cond1.stucco_lost_px,
            "seconds": round(seconds, 1),
            "condition_percent": {NAMES[c]: round(shares[NAMES[c]], 2) for c in sorted(TINT)},
            "condition_regions": stats1,
        },
        "done_when": dwc,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: v for k, v in dwc.items()}, indent=2))


if __name__ == "__main__":
    main()
