"""Daily report on one photo: what FLACA's current best analysis makes of it.

    python tools/daily_report.py --image wall.jpg --out report_dir/

Writes, into --out:
  01_original.jpg    the photo, about 1600 px
  02_colors.png      the color classes (FLACA's k-means) as a map with a legend
  03_condition.png   the condition map: paint loss per band (flaca.condition)
  04_shapes.png      outlines of the color regions on the photo
  05_geometry.png    an illumination estimate (large-scale lightness); wall plane and exclusions come later
  report.pdf         all of it in FLACA's report style, with the shares per class
  metrics.json       shares per class, run time, peak memory

This is the BASELINE: the engine as it was when the agents started (2026-12-11). The agents replace the parts
with better ones; the file names and metrics.json keys stay, so the reports can be compared day by day.
"""
import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from flaca import condition, scene  # noqa: E402
from flaca.io import fit_size, load_picture, resize_labels, resize_rgb  # noqa: E402
from flaca.names import name_clusters  # noqa: E402
from flaca.params import ColorParams  # noqa: E402
from flaca.pipeline import analyze_picture  # noqa: E402

DISPLAY_PX = 1600


def peak_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e6 if sys.platform == "darwin" else r / 1e3


def display_size(w, h):
    s = min(1.0, DISPLAY_PX / max(w, h))
    return int(round(w * s)), int(round(h * s))


def save_map(path, rgb_map, legend, title):
    """An image with a legend beside it, as PNG."""
    h, w = rgb_map.shape[:2]
    fig = plt.figure(figsize=(12, 12 * h / w * 0.82 + 0.6), dpi=110)
    ax = fig.add_axes([0.0, 0.0, 0.78, 0.95])
    ax.imshow(rgb_map)
    ax.set_axis_off()
    ax.set_title(title, fontsize=11)
    handles = [Patch(facecolor=np.array(c) / 255, edgecolor="0.4", label=l) for l, c in legend]
    fig.legend(handles=handles, loc="center right", fontsize=9, frameon=False)
    fig.savefig(path)
    plt.close(fig)


def color_classes(path, k):
    pic = load_picture(str(path))
    t0 = time.perf_counter()
    an = analyze_picture(pic, ColorParams(k=k, random_seed=42))
    name_clusters(an.result)
    return an, time.perf_counter() - t0


def condition_map(rgb, scene_res):
    """The condition map hook: paint loss per band (flaca.condition),
    reusing the scene step's wall mask, band detection and shading."""
    return condition.condition_map(rgb, scene_res)


CONDITION_CLASS_ORDER = (condition.INTACT, condition.LOSS, condition.DARK, condition.WHITE)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=8)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    metrics = {"engine": "2026-12-11 (scene-aware color classes, paint-loss condition map; shapes from the k-means baseline)",
               "image": Path(args.image).name}

    an, _t_an = color_classes(args.image, args.k)  # still used by 04 shapes
    W, H = an.size
    dw, dh = display_size(W, H)
    rgb = resize_rgb(an.picture.rgb, (dw, dh), an.picture.alpha)
    Image.fromarray(rgb).save(out / "01_original.jpg", quality=88)

    # 02 colors: scene-aware classes (flaca.scene), each shown in its mean
    # photo colour; the percentages are of the painted wall (stucco-lost strips excluded)
    t0 = time.perf_counter()
    res = scene.scene_map(rgb)
    cmap = np.zeros((dh, dw, 3), np.uint8)
    for c in res.classes:
        cmap[res.class_labels == c.index] = c.rgb
    legend = [(f"{c.label} {c.name} {c.percent:.1f} %{' (excluded)' if c.excluded else ''}", c.rgb)
              for c in res.classes]
    save_map(out / "02_colors.png", cmap, legend,
             f"Color classes (scene-aware, {res.model}, k={res.k}), % of the wall, each in its mean color")
    metrics["colors"] = [{"label": c.label, "name": c.name, "hex": c.hex, "munsell": c.munsell,
                          "percent": round(c.percent, 2), "excluded": c.excluded,
                          "band": c.band or None} for c in res.classes]
    metrics["colors_seconds"] = round(time.perf_counter() - t0, 2)
    metrics["scene"] = {"model": res.model, "size": res.token_size, "k": res.k, "regions": res.regions}
    metrics["shadow_corrected"] = True
    metrics["wall_share_pct"] = round(res.wall_share_pct, 2)

    # 02_scene: the scene regions, labelled; the stucco-lost strips are excluded
    cmap = np.zeros((dh, dw, 3), np.uint8)
    tab = plt.get_cmap("tab20")
    j = 0
    legend = []
    label_pts = []
    for r in res.regions:  # already ordered top to bottom
        color = (128, 128, 128) if r["excluded"] else tuple(int(v * 255) for v in tab(j % 20)[:3])
        if not r["excluded"]:
            j += 1
        cmap[res.labels == r["id"]] = color
        label = r["name"] + (" (excl.)" if r["excluded"] else "")
        legend.append((f"{label} {r['percent']:.1f} %", color))
        ys, xs = np.where(res.labels == r["id"])
        if len(ys):
            label_pts.append((label, int(xs.mean()), int(ys.mean()), color))
    # the PIL image is made AFTER the map is fully filled:
    # Image.fromarray copies the buffer
    cmap_img = Image.fromarray(cmap)
    draw = ImageDraw.Draw(cmap_img)
    for label, cx, cy, color in label_pts:
        bright = sum(color) / 3 > 140
        draw.text((cx - draw.textlength(label) / 2, cy - 6), label,
                  fill=(10, 10, 10) if bright else (245, 245, 245))
    save_map(out / "02_scene.png", np.asarray(cmap_img), legend,
             f"Scene regions ({res.model}, k={res.k}); excluded regions are not counted in the paint percentages")

    # 03 condition: paint loss per band (flaca.condition), reusing the scene step
    t0 = time.perf_counter()
    cond_res = condition_map(rgb, res)
    tint = rgb.astype(np.float32).copy()
    for c in CONDITION_CLASS_ORDER:
        m = cond_res.labels == c
        if m.any():
            tint[m] = 0.45 * rgb[m] + 0.55 * np.array(condition.CLASS_COLORS[c], np.float32)
    mapped = max(1, cond_res.mapped_px)
    cond_shares = {condition.CLASS_NAMES[c]: round(float((cond_res.labels == c).sum()) / mapped * 100.0, 2)
                   for c in CONDITION_CLASS_ORDER}
    save_map(out / "03_condition.png", tint.astype(np.uint8),
             [(f"{condition.CLASS_NAMES[c]} {cond_shares[condition.CLASS_NAMES[c]]:.1f} %",
               condition.CLASS_COLORS[c]) for c in CONDITION_CLASS_ORDER],
             f"Condition ({cond_res.model}): paint loss per band, % of the mapped wall surface")
    metrics["condition"] = {"model": cond_res.model, "percent": cond_shares}
    metrics["condition_regions"] = [
        {"region": r.name, "percent_of_wall": r.percent_of_wall,
         "intact_pct": r.shares["intact_pct"], "loss_pct": r.shares["loss_pct"],
         "dark_pct": r.shares["dark_pct"], "white_pct": r.shares["white_pct"]}
        for r in cond_res.regions]
    metrics["condition_seconds"] = round(time.perf_counter() - t0, 2)

    # 04 shapes: outlines of each color class's connected regions (speckles under 0.05 % left out)
    import cv2
    t0 = time.perf_counter()
    labels = resize_labels(an.labels, (dw, dh), an.result.k)
    shp = rgb.copy()
    min_area = 0.0005 * dw * dh
    n_shapes = 0
    for c in an.clusters:
        m = (labels == c.index).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnts = [x for x in cnts if cv2.contourArea(x) >= min_area]
        n_shapes += len(cnts)
        edge = tuple(int(v) for v in (255 - np.array(c.rgb)) // 2 + 64)
        cv2.drawContours(shp, cnts, -1, edge, 2)
    save_map(out / "04_shapes.png", shp, [(f"{n_shapes} regions over 0.05 % of the image", (0, 0, 0))],
             "Shapes: outlines of the color-class regions")
    metrics["shapes"] = {"regions": n_shapes, "seconds": round(time.perf_counter() - t0, 2)}

    # 05 geometry: only an illumination estimate for now (large-scale lightness)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    L = lab[..., 0].astype(np.float32)
    shade = cv2.GaussianBlur(L, (0, 0), sigmaX=max(dw, dh) / 40)
    shade_rgb = plt.get_cmap("magma")((shade - shade.min()) / max(1e-6, np.ptp(shade)))[..., :3]
    save_map(out / "05_geometry.png", (shade_rgb * 255).astype(np.uint8),
             [(f"lightness range {shade.min() / 2.55:.0f}–{shade.max() / 2.55:.0f} L*", (230, 120, 60))],
             "Geometry: illumination estimate only (no wall plane, no projection correction yet)")
    metrics["illumination_L_range"] = [round(float(shade.min() / 2.55), 1), round(float(shade.max() / 2.55), 1)]

    metrics["seconds_total"] = round(time.perf_counter() - t_start, 2)
    metrics["peak_memory_mb"] = round(peak_mb(), 0)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # report.pdf
    from flaca.report import ReportPDF
    pdf = ReportPDF("FLACA daily report")
    pdf.add_page()
    pdf.heading(f"Daily report · {time.strftime('%Y-%m-%d')}")
    pdf.para(f"Photo: {metrics['image']} ({W} x {H} px). Engine: {metrics['engine']}. "
             f"Run time {metrics['seconds_total']} s, peak memory {metrics['peak_memory_mb']:.0f} MB.")
    pdf.para(f"Color classes are scene-aware (flaca.scene, engine: {res.model}): scene regions come from "
             f"clustering DINOv2 patch features (k={res.k}), the lightness is shadow-corrected "
             f"(L' = L minus the smooth shading estimate, sigma = max(w,h)/40), each region is split "
             f"into 1-3 colour classes in (L', a*, b*), and the painted bands - horizontal strips "
             f"dominated by one paint family, found from the row profile of the paint fraction - are "
             f"their own classes, worn paint included. The top and bottom zones, where the "
             f"stucco is completely lost, are part of the wall (checked by the person), not a "
             f"ceiling or a floor: they are excluded from the colour percentages, which are "
             f"relative to the painted wall only (wall = {res.wall_share_pct:.1f} % of the "
             f"photo). The condition map (flaca.condition) assigns every paint-region pixel to "
             f"intact / loss-to-plaster / dark patch / white deposit by nearest prototype in "
             f"shadow-corrected colour plus local texture; the stucco-lost zones count as loss. "
             f"The shapes are the outlines of the color-class regions (k-means baseline). The "
             f"geometry page shows only a lightness-based illumination estimate so far.")
    for f, title in (("01_original.jpg", "Photo"), ("02_colors.png", "Color classes"),
                     ("02_scene.png", "Scene regions"), ("03_condition.png", "Condition"),
                     ("04_shapes.png", "Shapes"), ("05_geometry.png", "Geometry and illumination")):
        pdf.add_page()
        pdf.heading(title, size=13)
        pdf.image(str(out / f), w=180)
    pdf.add_page()
    pdf.heading("Shares", size=13)
    pdf.line_text(f"Percentages are of the painted wall only (wall = {res.wall_share_pct:.1f} % of the "
                  f"photo; the stucco-lost zones are excluded from the colour percentages and "
                  f"counted as loss on the condition map).", size=9, h=5)
    pdf.line_text("", h=3)
    for c in metrics["colors"]:
        pdf.line_text(f"{c['label']}  {c['name']}  {c['hex']}  {c['munsell']}  {c['percent']:.1f} %", size=9, h=5)
    cond_m = metrics["condition"]
    pdf.line_text("", h=3)
    pdf.line_text(f"Condition ({cond_m['model']}), % of the mapped wall surface (the painted "
                  f"regions plus the stucco-lost zones, which count as loss):", size=9, h=5)
    for k, v in cond_m["percent"].items():
        pdf.line_text(f"  {k}: {v:.1f} %", size=9, h=5)
    for r in metrics["condition_regions"]:
        pdf.line_text(f"{r['region']}: {r['intact_pct']:.1f} % still painted, "
                      f"{r['loss_pct']:.1f} % lost to plaster, {r['dark_pct']:.1f} % dark, "
                      f"{r['white_pct']:.1f} % white ({r['percent_of_wall']:.1f} % of the wall)",
                      size=9, h=5)
    (out / "report.pdf").write_bytes(pdf.output_bytes())
    print(json.dumps({k: metrics[k] for k in ("seconds_total", "peak_memory_mb", "shapes")}, indent=None))


if __name__ == "__main__":
    main()
