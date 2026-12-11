"""Daily report on one photo: what FLACA's current best analysis makes of it.

    python tools/daily_report.py --image wall.jpg --out report_dir/ [--models /lab/models/damage_model]

Writes, into --out:
  01_original.jpg    the photo, about 1600 px
  02_colors.png      the color classes (FLACA's k-means) as a map with a legend
  03_condition.png   the condition map (damage_model), when a trained model is available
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
from PIL import Image  # noqa: E402

from flaca.io import fit_size, load_picture, resize_labels, resize_rgb  # noqa: E402
from flaca.names import name_clusters  # noqa: E402
from flaca.params import ColorParams  # noqa: E402
from flaca.pipeline import NOT_ANALYZED, analyze_picture  # noqa: E402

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


def condition(models_dir, rgb):
    """damage_model's class map, or None with the reason."""
    try:
        from damage_model import config as dm_config
        from damage_model.model import classify
        import joblib
    except Exception as e:  # noqa: BLE001
        return None, f"damage_model not importable: {e}"
    for name in ("condition_v1", "condition_v2", "binary_v1"):
        d = Path(models_dir) / name
        if (d / "forest.joblib").exists():
            try:
                info = json.loads((d / "model.json").read_text())
                classes = info.get("classes") or dm_config.CLASSES
                forest = joblib.load(d / "forest.joblib")
                labels, small = classify(forest, rgb)
                return (name, classes, labels, small), ""
            except Exception as e:  # noqa: BLE001
                return None, f"{name} did not run: {type(e).__name__}: {e}"
    return None, f"no trained forest model in {models_dir}"


CONDITION_COLORS = {"intact": (40, 40, 40), "loss": (255, 200, 0), "damaged": (255, 200, 0), "crack": (220, 30, 30),
                    "stain": (40, 110, 255), "moss": (40, 170, 60), "white": (245, 245, 245),
                    "dark": (120, 0, 160)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--models", default=os.environ.get("FLACA_DAMAGE_MODELS", "/lab/models/damage_model"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    metrics = {"engine": "baseline 2026-12-11 (FLACA v2 k-means + damage_model forest)", "image": Path(args.image).name}

    an, t_colors = color_classes(args.image, args.k)
    W, H = an.size
    dw, dh = display_size(W, H)
    rgb = resize_rgb(an.picture.rgb, (dw, dh), an.picture.alpha)
    Image.fromarray(rgb).save(out / "01_original.jpg", quality=88)

    # 02 colors
    labels = resize_labels(an.labels, (dw, dh), an.result.k)
    pal = np.zeros((256, 3), np.uint8)
    for c in an.clusters:
        pal[c.index] = c.rgb
    pal[NOT_ANALYZED] = (255, 255, 255)
    cmap = pal[labels]
    legend = [(f"{c.label} {c.name} {c.percent:.1f} %", c.rgb) for c in an.clusters]
    save_map(out / "02_colors.png", cmap, legend, f"Color classes (k-means, k={args.k}), each shown in its mean color")
    metrics["colors"] = [{"label": c.label, "name": c.name, "hex": c.hex, "munsell": c.munsell,
                          "percent": round(c.percent, 2)} for c in an.clusters]
    metrics["colors_seconds"] = round(t_colors, 2)

    # 03 condition
    t0 = time.perf_counter()
    cond, why = condition(args.models, an.picture.rgb)
    if cond:
        name, classes, clab, small = cond
        cl = np.asarray(Image.fromarray(clab.astype(np.uint8)).resize((dw, dh), Image.NEAREST))
        cpal = np.array([CONDITION_COLORS.get(c, (128, 128, 128)) for c in classes], np.uint8)
        tint = (0.45 * rgb + 0.55 * cpal[np.minimum(cl, len(classes) - 1)]).astype(np.uint8)
        shares = {c: round(float((clab == i).mean() * 100), 2) for i, c in enumerate(classes)}
        save_map(out / "03_condition.png", tint, [(f"{c} {shares[c]:.1f} %", CONDITION_COLORS.get(c, (128, 128, 128)))
                                                  for c in classes], f"Condition ({name}, tinted over the photo)")
        metrics["condition"] = {"model": name, "percent": shares}
    else:
        metrics["condition"] = {"model": None, "why": why}
        save_map(out / "03_condition.png", (rgb * 0.35 + 160).astype(np.uint8), [("not available", (128, 128, 128))],
                 f"Condition: not available ({why[:90]})")
    metrics["condition_seconds"] = round(time.perf_counter() - t0, 2)

    # 04 shapes: outlines of each color class's connected regions (speckles under 0.05 % left out)
    import cv2
    t0 = time.perf_counter()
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
    pdf.para("Color classes come from FLACA's k-means on CIELab a*/b*; the condition map from damage_model's "
             "pixel forest; the shapes are the outlines of the color-class regions; the geometry page shows only "
             "a lightness-based illumination estimate so far.")
    for f, title in (("01_original.jpg", "Photo"), ("02_colors.png", "Color classes"),
                     ("03_condition.png", "Condition"), ("04_shapes.png", "Shapes"),
                     ("05_geometry.png", "Geometry and illumination")):
        pdf.add_page()
        pdf.heading(title, size=13)
        pdf.image(str(out / f), w=180)
    pdf.add_page()
    pdf.heading("Shares", size=13)
    for c in metrics["colors"]:
        pdf.line_text(f"{c['label']}  {c['name']}  {c['hex']}  {c['munsell']}  {c['percent']:.1f} %", size=9, h=5)
    cond_m = metrics["condition"]
    pdf.line_text("", h=3)
    if cond_m.get("model"):
        for k, v in cond_m["percent"].items():
            pdf.line_text(f"{k}: {v:.1f} %  ({cond_m['model']})", size=9, h=5)
    else:
        pdf.line_text(f"Condition: not available ({cond_m['why'][:100]})", size=9, h=5)
    (out / "report.pdf").write_bytes(pdf.output_bytes())
    print(json.dumps({k: metrics[k] for k in ("seconds_total", "peak_memory_mb", "shapes")}, indent=None))


if __name__ == "__main__":
    main()
