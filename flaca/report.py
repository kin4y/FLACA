"""Reports shared by every tool: PDF, CSV and JSON.

Images go into the PDF straight from memory (no temporary files). Text uses
the DejaVu Sans font that ships with matplotlib, so names in any script work.
"""
import csv
import io
import os

import numpy as np
from fpdf import FPDF
from PIL import Image

from . import version_string

_FONT_DIR = None


def _font_dir():
    global _FONT_DIR
    if _FONT_DIR is None:
        import matplotlib
        _FONT_DIR = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
    return _FONT_DIR


class ReportPDF(FPDF):
    def __init__(self, title="FLACA report"):
        super().__init__()
        self.report_title = title
        self.add_font("DejaVu", "", os.path.join(_font_dir(), "DejaVuSans.ttf"))
        self.add_font("DejaVu", "B", os.path.join(_font_dir(), "DejaVuSans-Bold.ttf"))
        self.set_auto_page_break(True, margin=15)
        self.set_title(title)
        self.set_creator(version_string())

    def footer(self):
        self.set_y(-12)
        self.set_font("DejaVu", "", 7)
        self.set_text_color(130)
        self.cell(0, 6, f"{version_string()}  ·  page {self.page_no()}", align="C")
        self.set_text_color(0)

    def heading(self, text, size=16, color=(0, 0, 0)):
        self.set_font("DejaVu", "B", size)
        self.set_text_color(*color)
        self.cell(0, size * 0.75, text, new_x="LMARGIN", new_y="NEXT")
        self.set_text_color(0)

    def line_text(self, text, size=10, bold=False, color=0, h=6):
        self.set_font("DejaVu", "B" if bold else "", size)
        self.set_text_color(color)
        self.cell(0, h, text, new_x="LMARGIN", new_y="NEXT")
        self.set_text_color(0)

    def para(self, text, size=9, h=5):
        self.set_font("DejaVu", "", size)
        self.multi_cell(0, h, text, new_x="LMARGIN", new_y="NEXT")

    def image_array(self, arr, w, x=None):
        """Places an RGB/RGBA/grayscale uint8 array, `w` mm wide."""
        img = Image.fromarray(np.ascontiguousarray(arr))
        if img.mode == "RGBA":
            bg = Image.new("RGB", img.size, (255, 255, 255))
            bg.paste(img, mask=img.split()[3])
            img = bg
        self.image(img, x=x if x is not None else self.l_margin, w=w)

    def image_png(self, png_bytes, w, x=None):
        self.image(io.BytesIO(png_bytes), x=x if x is not None else self.l_margin, w=w)

    def image_jpeg(self, rgb, w, x=None, quality=88):
        """A photo, stored as JPEG (much smaller than the lossless default)."""
        from .io import encode_jpeg
        self.image(io.BytesIO(encode_jpeg(np.ascontiguousarray(rgb), quality)), x=x if x is not None else self.l_margin,
                   w=w)

    def output_bytes(self):
        return bytes(self.output())


# --------------------------------------------------------------------------------------
# Annotator
# --------------------------------------------------------------------------------------

ADJ_LABELS = {"bri": "brightness", "con": "contrast", "sat": "saturation", "hue": "hue shift", "gam": "gamma",
              "sha": "sharpness", "blu": "blur", "tem": "temperature", "tin": "tint", "den": "denoise"}


def _adjustments_text(adjs):
    from .annotate import ADJ_DEFAULTS
    changed = [f"{ADJ_LABELS.get(k, k)} {v:g}" for k, v in (adjs or {}).items()
               if k in ADJ_DEFAULTS and float(v) != ADJ_DEFAULTS[k]]
    return ", ".join(changed) if changed else "none (the photo as uploaded)"


def _chip(pdf, rgb, w=4, h=3.5):
    x, y = pdf.get_x(), pdf.get_y()
    pdf.set_fill_color(*[int(v) for v in rgb])
    pdf.set_draw_color(150)
    pdf.rect(x + 1, y + 1, w, h, style="FD")
    pdf.set_draw_color(0)


def _hex_rgb(h):
    h = h.lstrip("#")
    return [int(h[i:i + 2], 16) for i in (0, 2, 4)]


def _ensure_space(pdf, mm):
    if pdf.get_y() + mm > pdf.page_break_trigger:
        pdf.add_page()


def annotator_pdf(sess, composite):
    """The annotator's report, in the same style as the color analysis report.

    Page 1: the photo, the adjusted photo with the object, every category with its shares.
    Then one section per category (its pixels and its selections), the suggested colors, and
    how the selections were made.
    """
    from . import __version__, git_hash
    orig, adj = sess["raw_orig"], sess["raw_adj"]
    obj = sess.get("object_mask")
    h, w = orig.shape[:2]
    layers = sess["layers"]

    def shares(mask):
        img = float(mask.mean() * 100) if mask is not None else 0.0
        o = float((mask & obj).sum() / obj.sum() * 100) if mask is not None and obj is not None and obj.any() else None
        return img, o

    pdf = ReportPDF("FLACA color marking")
    pdf.add_page()
    pdf.heading("FLACA color marking", 18, (15, 118, 110))
    pdf.line_text(f"{sess.get('filename') or 'image'}  ·  {_now()}  ·  FLACA {__version__} ({git_hash()})", size=8,
                  color=110)
    pdf.ln(2)
    w_img = 88
    y0 = pdf.get_y()
    pdf.image_jpeg(orig, w=w_img)
    y1 = pdf.get_y()
    pdf.set_y(y0)
    pdf.image_jpeg(_overlay_outline(adj, obj) if obj is not None else adj, w=w_img, x=pdf.l_margin + w_img + 4)
    pdf.set_y(max(y1, pdf.get_y()) + 1)
    pdf.set_font("DejaVu", "", 7)
    pdf.set_text_color(110)
    caption = f"Left: the photo ({w} x {h} px working copy). Right: with the adjustments, which the marking used"
    caption += (f"; outlined: the object FLACA found ({obj.mean() * 100:.1f} % of the image)." if obj is not None
                else ". No separate object was found: shares refer to the whole image.")
    pdf.multi_cell(0, 3.5, caption, new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0)
    pdf.ln(2)

    pdf.line_text("Summary", size=11, bold=True)
    n_sel = sum(len(L["subs"]) for L in layers.values())
    pdf.para(f"{len(layers)} categor{'y' if len(layers) == 1 else 'ies'} with {n_sel} saved selection"
             f"{'' if n_sel == 1 else 's'}. Adjustments: {_adjustments_text(sess.get('adjs'))}.")
    if layers:
        cols = [("", 6), ("Category", 62), ("Selections counted", 34), ("% of object", 28), ("% of image", 28)]
        pdf.set_font("DejaVu", "B", 7.5)
        for name, cw in cols:
            pdf.cell(cw, 5, name, border="B")
        pdf.ln()
        pdf.set_font("DejaVu", "", 7.5)
        for name, L in layers.items():
            img, o = shares(composite(L))
            first = L["subs"][0]["hex"] if L["subs"] else "#888888"
            _chip(pdf, _hex_rgb(first))
            pdf.cell(6, 5.5, "")
            active = sum(1 for s_ in L["subs"] if s_["active"])
            for (_, cw), v in zip(cols[1:], [name[:40], f"{active} of {len(L['subs'])}",
                                             f"{o:.2f}" if o is not None else "-", f"{img:.2f}"]):
                pdf.cell(cw, 5.5, v)
            pdf.ln()
    else:
        pdf.para("No selections were saved.")

    for name, L in layers.items():
        comp = composite(L)
        img, o = shares(comp)
        _ensure_space(pdf, 120)
        pdf.ln(4)
        pdf.line_text(f"Category: {name}", size=12, bold=True)
        pdf.line_text((f"{o:.2f} % of the object  ·  " if o is not None else "") + f"{img:.2f} % of the image",
                      size=8.5, color=90)
        iso = np.full_like(adj, 255)
        if comp is not None:
            iso[comp] = adj[comp]
        pdf.image_jpeg(iso, w=120)
        pdf.set_font("DejaVu", "", 6.5)
        pdf.set_text_color(110)
        pdf.cell(0, 4, "Only the pixels of the counted selections, on white.", new_x="LMARGIN", new_y="NEXT")
        pdf.set_text_color(0)
        cols = [("", 6), ("Selection", 40), ("Color", 18), ("Tolerance", 16), ("Weights L* a* b*", 28),
                ("% of image", 18), ("% of object", 18), ("Counted", 14)]
        pdf.set_font("DejaVu", "B", 7)
        for nm, cw in cols:
            pdf.cell(cw, 5, nm, border="B")
        pdf.ln()
        pdf.set_font("DejaVu", "", 7)
        for s_ in L["subs"]:
            _chip(pdf, _hex_rgb(s_["hex"]))
            pdf.cell(6, 5.5, "")
            wts = (s_.get("params") or {}).get("weights") or (1, 1, 1)
            _, so = shares(s_["mask"])
            vals = [(s_["label"] or s_["hex"])[:28], s_["hex"], f"{s_['thr']:g}",
                    " / ".join(f"{float(v):g}" for v in wts), f"{s_['pct']:.2f}", f"{so:.2f}" if so is not None else "-",
                    "yes" if s_["active"] else "no"]
            for (_, cw), v in zip(cols[1:], vals):
                pdf.cell(cw, 5.5, v)
            pdf.ln()
        saved_adjs = {_adjustments_text((s_.get("params") or {}).get("adjustments")) for s_ in L["subs"]
                      if (s_.get("params") or {}).get("adjustments") is not None}
        if saved_adjs and saved_adjs != {_adjustments_text(sess.get("adjs"))}:
            pdf.para("Adjustments when these selections were made: " + "; ".join(sorted(saved_adjs)) + ".", size=7, h=3.6)

    clusters = sess.get("clusters") or []
    if clusters:
        _ensure_space(pdf, 40)
        pdf.ln(4)
        pdf.line_text("Suggested colors", size=11, bold=True)
        cp = sess.get("cluster_params") or {}
        if cp:
            pdf.para(f"k-means on the a*/b* color bins of the adjusted photo: {cp.get('k')} colors, dark limit "
                     f"L* < {cp.get('L_thresh')}, grey limit chroma < {cp.get('C_thresh')}, detail level "
                     f"{cp.get('ab_step')}.", size=8, h=4)
        pdf.set_font("DejaVu", "", 7.5)
        for c in clusters:
            _chip(pdf, _hex_rgb(c["hex"]))
            pdf.cell(6, 5, "")
            pdf.cell(0, 5, f"{c.get('label', '')}  {c.get('name') or ''}  {c['hex']}  {c['percent']:.2f} %"
                     + (f"  (Munsell ≈ {c['munsell']})" if c.get("munsell") else ""), new_x="LMARGIN", new_y="NEXT")

    _ensure_space(pdf, 45)
    pdf.ln(4)
    pdf.line_text("How the selections were made", size=11, bold=True)
    pdf.para("A pixel belongs to a selection when its color difference to the selection's color is at most the "
             "tolerance: ΔE = √(wL·ΔL*² + wa·Δa*² + wb·Δb*²) in CIELab (D65), measured on the adjusted photo, "
             "with the tolerance in steps of 0.1. A category is the union of its counted selections, so pixels in "
             "several selections count once. Shares are pixel counts relative to the whole image and to the "
             "object FLACA found automatically.", size=8, h=4)
    pdf.para("To check or continue this work, keep the project file (Save project): it holds the photo and every "
             "selection exactly.", size=8, h=4)
    return pdf.output_bytes()


# --------------------------------------------------------------------------------------
# Color analysis tables
# --------------------------------------------------------------------------------------

CSV_COLUMNS = ["cluster", "name", "munsell", "percent", "pixels", "hex", "R", "G", "B", "L*", "a*", "b*"]


def cluster_rows(result):
    rows = []
    for c in result.clusters:
        rows.append({"cluster": c.label, "name": c.name, "munsell": c.munsell, "percent": round(c.percent, 4),
                     "pixels": c.count, "hex": c.hex, "R": c.rgb[0], "G": c.rgb[1], "B": c.rgb[2],
                     "L*": round(c.lab[0], 3), "a*": round(c.lab[1], 3), "b*": round(c.lab[2], 3)})
    return rows


def rows_csv(rows, columns):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=columns, extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow(r)
    return buf.getvalue()


# --------------------------------------------------------------------------------------
# Color analysis exports
# --------------------------------------------------------------------------------------

def _now():
    import datetime
    return datetime.datetime.now(datetime.timezone.utc).astimezone().isoformat(timespec="seconds")


def group_rows(groups, ppm=None):
    """One table row per (edited) cluster, as dicts (CSV, PDF and JSON use the same values)."""
    rows = []
    for g in groups:
        st = g.get("stats") or {}
        row = {"cluster": g["label"], "name": g["name"], "munsell_approx": g.get("munsell", ""),
               "percent": round(g["percent"], 4), "percent_of_object": round(g.get("percent_of_object", g["percent"]), 4),
               "pixels": g["count"], "hex": g["hex"], "R": g["rgb"][0], "G": g["rgb"][1], "B": g["rgb"][2],
               "L*": g["lab"][0], "a*": g["lab"][1], "b*": g["lab"][2],
               "patches": st.get("patches", ""), "largest_patch_pct": st.get("largest_patch_pct", ""),
               "mean_patch_px": st.get("mean_patch_px", ""), "spread": st.get("spread", ""), "pattern": st.get("pattern", "")}
        if "area_mm2" in g:
            row["area_cm2"] = round(g["area_mm2"] / 100.0, 4)
        if "area_mesh" in g:
            row["area_model_units2"] = round(g["area_mesh"], 6)
            row["percent_surface"] = round(g.get("percent_surface", 0.0), 4)
        rows.append(row)
    return rows


GROUP_CSV_COLUMNS = ["cluster", "name", "munsell_approx", "percent", "percent_of_object", "pixels", "area_cm2",
                     "area_model_units2", "percent_surface", "hex", "R", "G", "B", "L*", "a*", "b*", "patches",
                     "largest_patch_pct", "mean_patch_px", "spread", "pattern"]


def analysis_csv(data):
    rows = group_rows(data["clusters"])
    cols = [c for c in GROUP_CSV_COLUMNS if any(c in r for r in rows)]
    return rows_csv(rows, cols)


REPRODUCE_HOW = ("In FLACA: open the same image, switch on Advanced and use 'Repeat an earlier analysis' "
                 "in step 2 with the JSON export. By hand: upload the same image (same SHA-256), use the same "
                 "outline, enter these parameters (random_seed is fixed) and apply the same merges and names.")


def reproduce_block(data, upload_meta, outline_mask_png=None):
    """What re-creates the same result: the image fingerprint, the outline, the parameters and the edits.

    outline_mask_png: the exact measured area (PNG, 255 = measured) for outlines that cannot be
    rebuilt from a few numbers (automatic and smart detection); the JSON export includes it.
    """
    o = data.get("outline") or {}
    outline = {"mode": o.get("mode"), "polygons": o.get("polygons") if o.get("mode") == "polygons" else None,
               "detection": (o.get("detection") or {}).get("method")}
    if o.get("mode") == "auto":
        outline["multi"] = bool(o.get("multi"))
    if outline_mask_png is not None:
        import base64
        outline["mask_png"] = base64.b64encode(outline_mask_png).decode()
    return {
        "image_sha256": upload_meta.get("digest"),
        "outline": outline,
        "params": data["params"],
        "edits": data.get("edits"),
        "how": REPRODUCE_HOW,
    }


def analysis_export(data, upload_meta, outline_mask_png=None):
    """The full JSON export (reproducible: parameters, outline, image fingerprint, results)."""
    from . import __version__, git_hash
    return {
        "flaca": {"version": __version__, "git": git_hash(), "exported": _now(), "format": "flaca-color-analysis/1"},
        "image": {"filename": upload_meta.get("filename"), "sha256": upload_meta.get("digest"),
                  "width": data["image"]["width"], "height": data["image"]["height"]},
        "parameters": data["params"],
        "options_that_change_numbers": data.get("changes_numbers", []),
        "outline": data.get("outline"),
        "scale": data.get("scale"),
        "mesh": data.get("mesh"),
        "results": {
            "measured_pixels": data["total"], "object_pixels": data["object_pixels"], "excluded": data["excluded"],
            "notes": data["notes"], "clusters": group_rows(data["clusters"]),
            "original_clusters": data["original_clusters"], "edits": data.get("edits"),
            "shape": data.get("shape"), "texture": data.get("texture"),
        },
        "reproduce": reproduce_block(data, upload_meta, outline_mask_png),
    }


def label_map_full(an, remap):
    """Full-resolution label map with the merges applied."""
    from .edits import remap_labels
    return remap_labels(an.labels, remap)


def masks_zip(an, data, upload_meta, outline_mask_png=None):
    """ZIP: full-resolution label map, one mask PNG per color, palette, parameters, table."""
    import json as _json
    import re
    import zipfile
    from .io import encode_png
    labels = label_map_full(an, data["remap"])
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("label_map.png", encode_png(labels))
        for g in data["clusters"]:
            safe = re.sub(r"[^A-Za-z0-9_-]+", "_", f"{g['label']}_{g['name']}").strip("_")[:60]
            z.writestr(f"masks/{safe}.png", encode_png(((labels == g["index"]) * 255).astype(np.uint8)))
        z.writestr("palette.json", _json.dumps([{k: g[k] for k in ("index", "label", "name", "munsell", "hex", "rgb", "lab",
                                                                     "count", "percent")} for g in data["clusters"]],
                                               indent=1))
        z.writestr("analysis.json", _json.dumps(analysis_export(data, upload_meta, outline_mask_png), indent=1,
                                                default=str))
        z.writestr("colors.csv", analysis_csv(data))
        z.writestr("README.txt", "label_map.png: one byte per pixel, the value is the color group index "
                                 "(see palette.json); 255 = not measured, 251-254 = left out on request.\n"
                                 "masks/: one black-and-white mask per color group (white = this color).\n")
    return buf.getvalue()


def _overlay_outline(rgb, region):
    import cv2
    out = (rgb * np.where(region, 1.0, 0.35)[..., None]).astype(np.uint8)
    contours, _ = cv2.findContours(region.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (255, 255, 255), max(2, rgb.shape[1] // 300))
    cv2.drawContours(out, contours, -1, (225, 29, 116), max(1, rgb.shape[1] // 600))
    return out


def _cluster_map(rgb, labels, groups):
    out = np.full_like(rgb, 255)
    for g in groups:
        out[labels == g["index"]] = g["rgb"]
    excluded = (labels >= 250) & (labels < 255)
    out[excluded] = (rgb[excluded] * 0.5).astype(np.uint8)
    return out


def _compact_json(obj, indent=0):
    """JSON with objects indented and lists on one line (shorter to print; still valid JSON)."""
    import json as _json
    if isinstance(obj, dict) and obj:
        pad = " " * (indent + 1)
        body = ",\n".join(f"{pad}{_json.dumps(k)}: {_compact_json(v, indent + 1)}" for k, v in obj.items())
        return "{\n" + body + "\n" + " " * indent + "}"
    return _json.dumps(obj, default=str)


def analysis_pdf(an, data, upload_meta, figures):
    """The PDF report. figures: {"panels": png bytes, "pie": png bytes}."""
    from . import __version__, git_hash
    from .edits import remap_labels
    rgb, labels, _ = an.preview(1.0)
    labels = remap_labels(labels, data["remap"])
    region = labels != 255
    pdf = ReportPDF("FLACA color analysis")
    pdf.add_page()
    pdf.heading("FLACA color analysis", 18, (15, 118, 110))
    pdf.line_text(f"{upload_meta.get('filename') or 'image'}  ·  {_now()}  ·  FLACA {__version__} ({git_hash()})",
                  size=8, color=110)
    pdf.ln(2)
    w_img = 88
    y0 = pdf.get_y()
    pdf.image_array(rgb, w=w_img)
    y1 = pdf.get_y()
    pdf.set_y(y0)
    pdf.image_array(_overlay_outline(rgb, region), w=w_img, x=pdf.l_margin + w_img + 4)
    pdf.set_y(max(y1, pdf.get_y()) + 1)
    pdf.set_font("DejaVu", "", 7)
    pdf.set_text_color(110)
    o = data.get("outline") or {}
    outline_txt = {"alpha": "transparent background of the upload", "auto": "detected automatically",
                   "polygons": "drawn by hand", "mask": "taken from an earlier analysis",
                   "none": "whole image"}.get(o.get("mode"), "-")
    pdf.cell(0, 4, f"Left: input image. Right: measured area ({outline_txt}).", new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0)
    pdf.ln(2)

    # Summary
    pdf.line_text("Summary", size=11, bold=True)
    pdf.para(f"{len(data['clusters'])} color groups from {data['total']:,} measured pixels "
             f"(object: {data['object_pixels']:,} px; image {data['image']['width']} x {data['image']['height']} px). "
             "Percentages are shares of the measured area.")
    for why, v in data["excluded"].items():
        pdf.para(f"Left out ({why}): {v['pixels']:,} px = {v['percent_of_object']:.2f} % of the object.")
    for n in data["notes"]:
        pdf.para(f"Note: {n}")
    if data.get("changes_numbers"):
        pdf.para("Optional extras on: " + ", ".join(data["changes_numbers"]) + ".")
    edits = data.get("edits") or {}
    changes = []
    if edits.get("merges"):
        changes.append("merged " + ", ".join(g["label"] for g in data["clusters"] if len(g["members"]) > 1))
    if edits.get("names"):
        changes.append(f"{len(edits['names'])} color(s) renamed")
    if changes:
        pdf.para("Edited after the analysis: " + "; ".join(changes) + ".")

    # Color table
    pdf.ln(1)
    pdf.line_text("Colors", size=11, bold=True)
    rows = group_rows(data["clusters"])
    has_area = any("area_cm2" in r for r in rows)
    has_mesh = any("area_model_units2" in r for r in rows)
    cols = [("", 6), ("Group", 17), ("Name", 30), ("Munsell ≈", 20), ("L* a* b*", 30), ("RGB / hex", 30), ("%", 13)]
    if has_area:
        cols.append(("cm²", 15))
    if has_mesh:
        cols.append((f"{(data.get('mesh') or {}).get('unit', 'm')}²", 15))
        cols.append(("% surf.", 12))
    cols.append(("Patches", 13))
    pdf.set_font("DejaVu", "B", 7)
    for name, w in cols:
        pdf.cell(w, 5, name, border="B")
    pdf.ln()
    pdf.set_font("DejaVu", "", 7)
    for g, r in zip(data["clusters"], rows):
        x, y = pdf.get_x(), pdf.get_y()
        pdf.set_fill_color(*g["rgb"])
        pdf.rect(x + 1, y + 1, 4, 3.5, style="F")
        pdf.cell(6, 5.5, "")
        vals = [r["cluster"], r["name"], r["munsell_approx"], f"{r['L*']:.1f} {r['a*']:.1f} {r['b*']:.1f}",
                f"{r['R']},{r['G']},{r['B']} {r['hex']}", f"{r['percent']:.2f}"]
        if has_area:
            vals.append(f"{r.get('area_cm2', 0):.2f}")
        if has_mesh:
            vals.append(f"{r.get('area_model_units2', 0):.4g}")
            vals.append(f"{r.get('percent_surface', 0):.1f}")
        vals.append(f"{r['patches']}")
        for (name, w), v in zip(cols[1:], vals):
            pdf.cell(w, 5.5, str(v)[:28])
        pdf.ln()
    pdf.set_font("DejaVu", "", 6.5)
    pdf.set_text_color(110)
    pdf.multi_cell(0, 3.5, "Munsell notations are the nearest chips of the Munsell renotation data to the screen "
                   "color; a physical chart under controlled light remains the reference. Patches: connected areas "
                   "larger than 0.005 % of the measured area.", new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0)

    # Shape
    if data.get("shape"):
        s = data["shape"]
        pdf.ln(1)
        pdf.line_text("Shape", size=11, bold=True)
        parts = [f"area {s['area_px']:,.0f} px" + (f" = {s['area_cm2']:.2f} cm²" if "area_cm2" in s else ""),
                 f"length x width {s['length_px']:.0f} x {s['width_px']:.0f} px" +
                 (f" ({s['length_mm']:.1f} x {s['width_mm']:.1f} mm)" if "length_mm" in s else ""),
                 f"perimeter {s['perimeter_px']:.0f} px", f"aspect ratio {s['aspect_ratio']}",
                 f"circularity {s['circularity']}", f"solidity {s['solidity']}", f"convexity {s['convexity']}",
                 f"equivalent diameter {s['equivalent_diameter_px']:.0f} px", f"orientation {s['orientation_deg']}°"]
        pdf.para(", ".join(parts) + ".")

    # Charts and map
    pdf.add_page()
    pdf.line_text("Color map and charts", size=11, bold=True)
    pdf.image_array(_cluster_map(rgb, labels, data["clusters"]), w=120)
    pdf.ln(2)
    if figures.get("pie"):
        pdf.image_png(figures["pie"], w=85)
    if figures.get("panels"):
        pdf.image_png(figures["panels"], w=180)
    if figures.get("bins"):
        pdf.image_png(figures["bins"], w=180)

    # Parameters and reproduction
    import json as _json
    pdf.add_page()
    pdf.line_text("Parameters", size=11, bold=True)
    pdf.set_font("DejaVu", "", 7.5)
    for k, v in data["params"].items():
        pdf.cell(55, 4.2, k)
        pdf.cell(0, 4.2, str(v), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)
    pdf.line_text("Reproduce", size=11, bold=True)
    pdf.para("The JSON below re-creates this result: upload the same image (its SHA-256 fingerprint is included), "
             "use the same outline and enter these parameters. k-means uses the fixed random_seed, so the "
             "result is the same.", size=8)
    pdf.set_font("Courier", "", 6.5)
    # JSON escapes everything non-ASCII, so the core Courier font can print it; long lines wrap
    block = reproduce_block(data, upload_meta)
    if (data.get("outline") or {}).get("mode") in ("auto", "mask"):
        block["outline"]["mask_png"] = "(the exact outline: see the JSON export)"
    text = _compact_json(block)
    pdf.multi_cell(0, 3, text, new_x="LMARGIN", new_y="NEXT")
    return pdf.output_bytes()
