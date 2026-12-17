"""Measure the painted shapes of one photo (the E-6 done-when checks), and
save the images a human can look at.

    python tools/painted_shapes_check.py --image wall.jpg --out /lab/runs/painted_shapes

Writes into --out:
  photo.jpg              the display-size photo
  04_shapes.png          the photo with the shape outlines (per-type colours)
  masks.png              the four paint-family masks, one colour per type
  crops/*.jpg            the band, scallop zone and figures zone, from the photo
  shapes.json            every shape (type, area, outline length, bbox)
  metrics.json           run info and the done_when checks (a)-(f) of item E-6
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

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.ndimage import binary_closing, binary_erosion, label as nd_label  # noqa: E402

from flaca import condition, painted_shapes, scene  # noqa: E402
from flaca.io import load_picture, resize_rgb  # noqa: E402

CONNECT4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.int32)


def boundary_distance(mask):
    """(h, w) float32: distance of every pixel to the mask's 8-connected
    boundary (the same connectivity as the cv2.findContours contours)."""
    bnd = mask & ~binary_erosion(mask, structure=np.ones((3, 3), bool))
    return cv2.distanceTransform((~bnd).astype(np.uint8), cv2.DIST_L2, 0)


def contour_on_the_paint(contour, ref_mask):
    """(fraction of the contour within 3 px of the reference mask's
    boundary, fraction of the contour's interior that is the reference
    mask) - the 'outlines follow the paint, they are not random' check."""
    dist = boundary_distance(ref_mask)
    pts = contour.reshape(-1, 2)
    within = float(np.mean(dist[pts[:, 1], pts[:, 0]] <= 3.0))
    h, w = ref_mask.shape
    fill = np.zeros((h, w), bool)
    cv2.fillPoly(fill, [contour], True)
    paint = int((fill & ref_mask).sum()) / max(1, int(fill.sum()))
    return within, paint


def reference_masks(rgb, scene_res):
    """The paint-family masks each shape's outline must follow:
    per band family in the band rows, the yellow family in the scallop
    zone, the figure family in the figures zone, and each excluded strip."""
    _, ciel = condition.feature_grid(rgb)
    a, b = ciel[..., 1], ciel[..., 2]
    wm = scene_res.wall_mask
    famw = scene._band_family_mask(a, b, "warm")
    famg = scene._band_family_mask(a, b, "green")
    regions = condition.paint_regions(ciel, wm)
    zone = {name: mask for name, mask, _f in regions}
    bands = scene._painted_bands(ciel, wm)
    out = {"bands": {}, "scallop": None, "figure": None, "stucco": []}
    for family, y0, y1 in bands:
        fam = famw if family == "warm" else famg
        m = np.zeros_like(wm)
        m[y0:y1, :] = True
        m &= wm & fam
        out["bands"].setdefault(family, []).append((y0, y1, m))
    # the raw (unclosed) scallop family, as flaca.painted_shapes defines it
    out["scallop"] = painted_shapes._scallop_family(ciel, wm, bands)
    zf = zone[condition.REGION_NAMES[3]]
    out["figure"] = (famg | (famw & (b >= painted_shapes.OCHRE_BSTAR_MIN))) & zf
    for r in scene_res.regions:
        if r["excluded"]:
            out["stucco"].append(scene_res.labels == r["id"])
    return out, zone


def shape_reference(shape, refs):
    """The paint-family mask a shape's outline must follow."""
    if shape.type == painted_shapes.TYPE_BAND:
        m = np.zeros(refs["figure"].shape, bool)
        for y0, y1, bm in refs["bands"].get(shape.band, []):
            m |= bm
        return m
    if shape.type == painted_shapes.TYPE_SCALLOP:
        return refs["scallop"]
    if shape.type == painted_shapes.TYPE_FIGURE:
        return refs["figure"]
    # stucco-lost: the excluded region the shape's first contour point is in
    y, x = int(shape.contour[0, 0, 1]), int(shape.contour[0, 0, 0])
    for m in refs["stucco"]:
        if m[y, x]:
            return m
    return refs["stucco"][0]


def done_when(shapes1, shapes2, refs, zone, wall_px, img_px, shapes_seconds):
    dw = {}
    # (a) the red/brown band: 1-2 contours, each >= 90 % of its length
    # within 5 px of the warm-family boundary inside the band rows
    warm_bands = refs["bands"].get("warm", [])
    red = [(y0, y1, m) for y0, y1, m in warm_bands if y0 < 0.5 * m.shape[0]
           and int(m.sum()) >= 0.0015 * wall_px]
    red_shapes = [s for s in shapes1
                  if s.type == painted_shapes.TYPE_BAND and s.band == "warm"
                  and red and red[0][0] - 5 <= s.contour[:, 0, 1].min()
                  and s.contour[:, 0, 1].max() <= red[0][1] + 5]
    checks = []
    for s in red_shapes:
        m = red[0][2]
        dist = boundary_distance(m)
        pts = s.contour.reshape(-1, 2)
        frac = float(np.mean(dist[pts[:, 1], pts[:, 0]] <= 5.0))
        checks.append(round(frac, 4))
    dw["a_red_band"] = {
        "n_contours": len(red_shapes),
        "frac_within_5px": checks,
        "ok": 1 <= len(red_shapes) <= 2 and all(f >= 0.90 for f in checks),
    }
    # (b) >= 3 scallop outlines
    n_scallops = sum(1 for s in shapes1 if s.type == painted_shapes.TYPE_SCALLOP)
    dw["b_scallops"] = {"n": n_scallops, "ok": n_scallops >= 3}
    # (c) >= 5 figure outlines, union covering >= 20 % of the figures zone's
    # paint-family pixels, each >= 0.15 % of the wall
    figs = [s for s in shapes1 if s.type == painted_shapes.TYPE_FIGURE]
    zf = zone[condition.REGION_NAMES[3]]
    ffam = refs["figure"]
    h, w = zf.shape
    keep = np.zeros((h, w), bool)
    for s in figs:
        f = np.zeros((h, w), bool)
        cv2.fillPoly(f, [s.contour], True)
        keep |= f
    cover = int((keep & ffam).sum()) / max(1, int(ffam.sum())) * 100.0
    dw["c_figures"] = {
        "n": len(figs),
        "union_coverage_of_fig_family_pct": round(cover, 2),
        "min_area_wall_pct": round(min((s.area for s in figs), default=0) / wall_px * 100.0, 3),
        "zone_paint_family_pct_of_wall": round(int(ffam.sum()) / wall_px * 100.0, 2),
        "ok": len(figs) >= 5 and cover >= 20.0
              and all(s.area >= painted_shapes.FIGURE_MIN * wall_px for s in figs),
    }
    # (d) every outline follows the paint: >= 90 % of the contour within
    # 3 px of its paint-family boundary, >= 40 % of the interior paint-family
    per = []
    ok = True
    for s in shapes1:
        within, paint = contour_on_the_paint(s.contour, shape_reference(s, refs))
        good = within >= 0.90 and paint >= 0.40
        ok &= good
        per.append({"type": s.type, "band": s.band or None, "area": s.area,
                    "within_3px": round(within, 4), "interior_paint": round(paint, 4),
                    "ok": good})
    dw["d_outlines_follow_the_paint"] = {"ok": ok, "shapes": per,
                                         "n": len(per),
                                         "n_ok": sum(1 for p in per if p["ok"])}
    # (e) two runs identical (same shapes, same polygons)
    same = len(shapes1) == len(shapes2)
    if same:
        for a, b in zip(shapes1, shapes2):
            if (a.type, a.band, a.area, a.outline_length) != \
                    (b.type, b.band, b.area, b.outline_length) \
                    or not np.array_equal(a.polygon, b.polygon):
                same = False
                break
    dw["e_two_runs_identical"] = {"ok": bool(same), "n_shapes": len(shapes1)}
    # (f) the shapes step under 3 minutes (the report total < 10 min is
    # checked by the daily report run itself)
    dw["f_under_3_min"] = {"seconds": round(shapes_seconds, 1), "ok": shapes_seconds < 180.0}
    return dw


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", default="/lab/benchmark/wall_benchmark.jpeg")
    ap.add_argument("--out", default="/lab/runs/painted_shapes")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    pic = load_picture(args.image)
    W, H = pic.size
    s = min(1.0, 1600 / max(W, H))
    dw, dh = int(round(W * s)), int(round(H * s))
    rgb = resize_rgb(pic.rgb, (dw, dh), pic.alpha)
    Image.fromarray(rgb).save(out / "photo.jpg", quality=88)

    t0 = time.perf_counter()
    scene1 = scene.scene_map(rgb)
    t1 = time.perf_counter()
    shapes1 = painted_shapes.painted_shapes(rgb, scene1)
    t2 = time.perf_counter()
    scene2 = scene.scene_map(rgb)
    shapes2 = painted_shapes.painted_shapes(rgb, scene2)
    t3 = time.perf_counter()
    seconds = t3 - t0

    wall_px = int(scene1.wall_mask.sum())
    refs, zone = reference_masks(rgb, scene1)

    # 04_shapes.png through the daily report's save_map code path
    from tools.daily_report import save_map
    drawn = painted_shapes.draw_shapes(rgb, shapes1)
    n_by_type = {t: sum(1 for s in shapes1 if s.type == t) for t in painted_shapes.TYPE_ORDER}
    save_map(out / "04_shapes.png", drawn,
             [(f"{t} {n_by_type[t]} outlines", painted_shapes.TYPE_COLORS[t])
              for t in painted_shapes.TYPE_ORDER if n_by_type[t]],
             f"Painted shapes ({len(shapes1)} outlines): the outlines follow "
             f"the paint-family boundaries, not the color-class regions")

    # the four family masks, one colour per type, for a human look
    # (green bands get a yellow-ish tint so they are tellable from the figures)
    masks = np.zeros((dh, dw, 3), np.uint8)
    for _y0, _y1, m in refs["bands"].get("warm", []):
        masks[m] = painted_shapes.TYPE_COLORS[painted_shapes.TYPE_BAND]
    for _y0, _y1, m in refs["bands"].get("green", []):
        masks[m] = (255, 200, 0)
    masks[refs["scallop"]] = painted_shapes.TYPE_COLORS[painted_shapes.TYPE_SCALLOP]
    masks[refs["figure"]] = painted_shapes.TYPE_COLORS[painted_shapes.TYPE_FIGURE]
    for m in refs["stucco"]:
        masks[m] = painted_shapes.TYPE_COLORS[painted_shapes.TYPE_STUCCO]
    Image.fromarray(masks).save(out / "masks.png")

    # crops of the three painted zones, for a human look
    crops = out / "crops"
    crops.mkdir(exist_ok=True)
    for name, m in (("red_band", refs["bands"]["warm"][0][2] if refs["bands"].get("warm")
                     else np.zeros((dh, dw), bool)),
                    ("scallop_zone", refs["scallop"]),
                    ("figures_zone", refs["figure"])):
        if not m.any():
            continue
        ys, xs = np.where(m)
        y0, y1 = max(0, ys.min() - 10), min(dh, ys.max() + 11)
        x0, x1 = max(0, xs.min() - 10), min(dw, xs.max() + 11)
        Image.fromarray(rgb[y0:y1, x0:x1]).save(crops / f"{name}.jpg", quality=88)

    (out / "shapes.json").write_text(json.dumps(
        [s.to_dict() for s in shapes1], indent=2))

    dwc = done_when(shapes1, shapes2, refs, zone, wall_px, dw * dh, t2 - t1)
    metrics = {
        "display_size": [dw, dh],
        "run": {
            "scene_model": scene1.model,
            "wall_share_pct": scene1.wall_share_pct,
            "scene_seconds": round(t1 - t0, 1),
            "shapes_seconds": round(t2 - t1, 1),
            "total_seconds": round(t3 - t0, 1),
            "n_shapes": len(shapes1),
            "by_type": n_by_type,
            "shapes": [s.to_dict() for s in shapes1],
        },
        "done_when": dwc,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(dwc, indent=2))


if __name__ == "__main__":
    main()
