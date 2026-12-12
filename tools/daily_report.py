"""Daily report on one photo: what FLACA's current best analysis makes of it.

    python tools/daily_report.py --image wall.jpg --out report_dir/

Writes, into --out:
  01_original.jpg    the photo, about 1600 px
  02_colors.png      the color classes (FLACA's k-means) as a map with a legend
  03_condition.png   the condition map: paint loss per band
                     (flaca.condition); with --learned-condition and the
                     model files present (FLACA_MODELS_DIR/pixel-v1), the
                     learned pixel model (item E-9, off by default until
                     its fragmentation and run-time gates are met)
  04_shapes.png      the painted shapes (bands, scallops, figures, stucco-lost
                     edges) outlined on the photo (flaca.painted_shapes)
  05_geometry.png    an illumination estimate (large-scale lightness); wall plane and exclusions come later
  labels/            the scorer's contract maps (condition.png, colour.png),
                     at the 01_original.jpg size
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
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt  # noqa: E402
import cv2  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from flaca import condition, painted_shapes, pixel_features, pixel_model, scene  # noqa: E402
from flaca.io import load_picture, resize_rgb  # noqa: E402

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


def condition_map(rgb, scene_res):
    """The condition map hook: paint loss per band (flaca.condition),
    reusing the scene step's wall mask, band detection and shading."""
    return condition.condition_map(rgb, scene_res)


CONDITION_CLASS_ORDER = (condition.INTACT, condition.LOSS, condition.DARK, condition.WHITE)


def contract_condition_grid(scene_res, cond_res):
    """The contract's condition.png from the engine result (see
    contract_labels): the flaca.condition classes mapped onto the
    contract ids, the stucco-lost strips as 4, bare plaster as 2."""
    cl = np.asarray(cond_res.labels)
    wall = np.asarray(scene_res.wall_mask, bool)
    h, w = cl.shape
    if wall.shape != (h, w):
        raise ValueError("scene wall mask does not match the condition labels")

    cond = np.zeros((h, w), np.uint8)
    cond[~wall] = 4                    # the stucco-lost strips: not mural
    cond[wall & (cl == condition.INTACT)] = 1
    cond[wall & (cl == condition.LOSS)] = 2
    cond[wall & (cl == condition.DARK)] = 3
    cond[wall & (cl == condition.WHITE)] = 3
    cond[wall & (cl == condition.BG)] = 2   # bare plaster the module does not map
    return cond


def contract_colour_grid(scene_res, intact):
    """The contract's colour.png: one id per scene class (1..N, in class
    order), written only where that class's pixels are intact; 0
    elsewhere. intact: (h, w) bool of the pixels the adopted condition
    result calls intact paint."""
    class_labels = np.asarray(scene_res.class_labels)
    colour = np.zeros(class_labels.shape, np.uint8)
    intact = np.asarray(intact, bool)
    for c in scene_res.classes:
        colour[(class_labels == c.index) & intact] = c.index + 1
    return colour


def _label_shares(cond, colour):
    """Per-id share of the frame in % for the two contract maps."""
    total = cond.shape[0] * cond.shape[1]
    return {
        "condition": {str(v): round(float((cond == v).sum()) / total * 100.0, 2)
                      for v in range(5)},
        "colour": {str(v): round(float((colour == v).sum()) / total * 100.0, 2)
                   for v in np.unique(colour) if v > 0},
    }


def contract_labels(scene_res, cond_res):
    """The scorer's contract label maps of the current engine, at the display
    size (the 01_original.jpg frame).

    condition.png, 8-bit, the contract's condition classes (0-4):
      1  intact paint (flaca.condition INTACT)
      2  paint loss (flaca.condition LOSS, plus the wall pixels the condition
          module does not map: bare plaster)
      3  stain / deposit (flaca.condition DARK or WHITE)
      4  not mural (the scene step's stucco-lost strips)
      0  anything else
    colour.png, 8-bit: one id per flaca.scene class (1..N, in class order),
    written only where that class's pixels are condition INTACT; 0 elsewhere.
    The excluded (stucco-lost) classes get an id in the sequence but no
    pixels: the paint is 100 % gone there, so nothing is INTACT.

    Returns (condition_grid, colour_grid, shares): uint8 grids of the label
    size, and the per-id share of the frame in % (condition: ids 0-4,
    colour: the ids present).
    """
    cond = contract_condition_grid(scene_res, cond_res)
    colour = contract_colour_grid(scene_res, np.asarray(cond_res.labels) == condition.INTACT)
    return cond, colour, _label_shares(cond, colour)


def learned_condition_labels(rgb):
    """The learned pixel model's condition labels (the contract's
    condition.png, ids 1-4), or None when the model is not present: the
    flaca.condition engine below takes over (the item's fallback).

    The 43 per-pixel features are written to a memmap in a temp dir and
    predicted in row chunks, so the working set stays small (item E-9).
    Returns (labels uint8 grid, spec).
    """
    model = pixel_model.load()
    if model is None:
        return None
    clf, spec = model
    with tempfile.TemporaryDirectory(prefix="flaca_pixel_") as td:
        feat_path = os.path.join(td, "features.mmap")
        pixel_features.write_features_mmap(rgb, feat_path)
        feats = pixel_features.read_features(feat_path, rgb.shape[:2])
        labels = pixel_model.predict_rows(clf, feats)
        size = int(spec.get("slic_size", 0))
        if size:
            labels = pixel_model.slic_cleanup(labels, rgb, size)
    return labels.astype(np.uint8), spec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--learned-condition", action="store_true",
                    help="use the learned pixel condition model for 03 and "
                         "labels/condition.png when its files are present "
                         "(FLACA_MODELS_DIR/pixel-v1, item E-9). Off by "
                         "default: the model's scored run still misses the "
                         "fragmentation (<2.013) and run-time (<600 s) "
                         "gates, so the flaca.condition engine stays the "
                         "default until they pass.")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    metrics = {"engine": "2026-12-11 (scene-aware color classes, paint-loss condition map, painted shapes)",
               "image": Path(args.image).name}

    pic = load_picture(args.image)
    W, H = pic.size
    dw, dh = display_size(W, H)
    rgb = resize_rgb(pic.rgb, (dw, dh), pic.alpha)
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

    # 03 condition: the learned pixel model only when explicitly switched
    # on (--learned-condition) and its files are present
    # (FLACA_MODELS_DIR/pixel-v1, item E-9), else the paint-loss-per-band
    # engine (flaca.condition), reusing the scene step. The learned model's
    # scored run beats the engine on mIoU (0.699/0.729 vs 0.401) but misses
    # the fragmentation (<2.013) and run-time (<600 s) gates, so it stays
    # an experiment off by default.
    t0 = time.perf_counter()
    cond_res = None
    cond_lab, lspec = None, None
    learned = learned_condition_labels(rgb) if args.learned_condition else None
    if learned is not None:
        cond_lab, lspec = learned
        tint = rgb.astype(np.float32).copy()
        for c in pixel_model.CONDITION_CLASSES:
            m = cond_lab == c
            if m.any():
                tint[m] = 0.45 * rgb[m] + 0.55 * np.array(pixel_model.CONTRACT_COLORS[c], np.float32)
        total = dh * dw
        cond_shares = {pixel_model.CONTRACT_NAMES[c]: round(float((cond_lab == c).sum()) / total * 100.0, 2)
                       for c in pixel_model.CONDITION_CLASSES}
        save_map(out / "03_condition.png", tint.astype(np.uint8),
                 [(f"{pixel_model.CONTRACT_NAMES[c]} {cond_shares[pixel_model.CONTRACT_NAMES[c]]:.1f} %",
                   pixel_model.CONTRACT_COLORS[c]) for c in pixel_model.CONDITION_CLASSES],
                 f"Condition (learned pixel model, {lspec['algorithm']}, SLIC {lspec['slic_size']}): % of the frame")
        metrics["condition"] = {"model": f"pixel model {lspec['algorithm']}/SLIC {lspec['slic_size']}",
                                "percent": cond_shares}
        metrics["condition_regions"] = []
    else:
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

    # labels: the scorer's contract maps (labels/condition.png, labels/colour.png).
    # condition.png is the learned model's grid when it is present (the same
    # grid as 03), else the engine's mapping; colour.png is one id per scene
    # class on the adopted condition's intact (1) pixels
    t0 = time.perf_counter()
    if cond_lab is not None:
        colour_lab = contract_colour_grid(res, cond_lab == 1)
        label_shares = _label_shares(cond_lab, colour_lab)
        metrics["labels_model"] = f"pixel-v1 ({lspec['algorithm']}, SLIC {lspec['slic_size']})"
    else:
        cond_lab, colour_lab, label_shares = contract_labels(res, cond_res)
        metrics["labels_model"] = "engine"
    labels_dir = out / "labels"
    labels_dir.mkdir(exist_ok=True)
    Image.fromarray(cond_lab).save(labels_dir / "condition.png")
    Image.fromarray(colour_lab).save(labels_dir / "colour.png")
    metrics["labels"] = label_shares
    metrics["labels_seconds"] = round(time.perf_counter() - t0, 2)

    # 04 shapes: the painted shapes (bands, scallops, figures and the
    # stucco-lost edges), each a contour of a paint-family mask, so the
    # outlines follow the real painted boundaries (feedback of 2026-12-11)
    t0 = time.perf_counter()
    shapes = painted_shapes.painted_shapes(rgb, res)
    shp = painted_shapes.draw_shapes(rgb, shapes)
    n_by_type = {t: sum(1 for s in shapes if s.type == t) for t in painted_shapes.TYPE_ORDER}
    n_shapes = len(shapes)
    save_map(out / "04_shapes.png", shp,
             [(f"{t} {n_by_type[t]} outlines", painted_shapes.TYPE_COLORS[t])
              for t in painted_shapes.TYPE_ORDER if n_by_type[t]],
             f"Painted shapes ({n_shapes} outlines): the outlines follow the "
             f"paint-family boundaries, not the color-class regions")
    metrics["shapes"] = {"regions": n_shapes,
                         "by_type": {t: n_by_type[t] for t in painted_shapes.TYPE_ORDER},
                         "seconds": round(time.perf_counter() - t0, 2)}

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
    if lspec:
        cond_sentence = (f"The condition map (03, labels/condition.png) is a learned per-pixel model "
                         f"(flaca.pixel_model, {lspec['algorithm']}, SLIC majority vote at size "
                         f"{lspec['slic_size']}): 43 shadow-corrected CIELab, multi-scale filter and "
                         f"LBP texture features per pixel, trained on the two benchmark train strips "
                         f"with cross-strip validation; without the model files the flaca.condition "
                         f"engine takes over. Class 4 marks the stucco-lost zones (not mural).")
    else:
        cond_sentence = ("The condition map (flaca.condition) assigns every paint-region pixel to "
                         "intact / loss-to-plaster / dark patch / white deposit by nearest prototype in "
                         "shadow-corrected colour plus local texture; the stucco-lost zones count as loss.")
    pdf.para(f"Color classes are scene-aware (flaca.scene, engine: {res.model}): scene regions come from "
             f"clustering DINOv2 patch features (k={res.k}), the lightness is shadow-corrected "
             f"(L' = L minus the smooth shading estimate, sigma = max(w,h)/40), each region is split "
             f"into 1-3 colour classes in (L', a*, b*), and the painted bands - horizontal strips "
             f"dominated by one paint family, found from the row profile of the paint fraction - are "
             f"their own classes, worn paint included. The top and bottom zones, where the "
             f"stucco is completely lost, are part of the wall (checked by the person), not a "
             f"ceiling or a floor: they are excluded from the colour percentages, which are "
             f"relative to the painted wall only (wall = {res.wall_share_pct:.1f} % of the "
             f"photo). {cond_sentence} "
             f"The shapes (flaca.painted_shapes) outline the painted shapes - the bands, the "
             f"scallops, the figures and the stucco-lost edges - each as a contour of its "
             f"paint-family mask, so the outlines follow the real painted boundaries. The "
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
    cond_basis = ("% of the frame" if lspec else
                  "% of the mapped wall surface (the painted "
                  "regions plus the stucco-lost zones, which count as loss)")
    pdf.line_text(f"Condition ({cond_m['model']}), {cond_basis}:", size=9, h=5)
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
