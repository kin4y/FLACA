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

    def output_bytes(self):
        return bytes(self.output())


# --------------------------------------------------------------------------------------
# Annotator
# --------------------------------------------------------------------------------------

def annotator_pdf(sess, composite):
    """The annotator's report: one page per category, then the audit trail."""
    pdf = ReportPDF("FLACA annotator report")
    pdf.add_page()
    pdf.set_font("DejaVu", "B", 20)
    pdf.set_text_color(52, 152, 219)
    pdf.cell(0, 15, "FLACA Absolute Reproductivity Report", new_x="LMARGIN", new_y="NEXT", align="C")
    pdf.set_text_color(0)
    pdf.ln(10)
    adj = sess["raw_adj"]
    for name, data in sess["layers"].items():
        pdf.add_page()
        pdf.heading(f"Category: {name}")
        comp = composite(data)
        iso = np.full_like(adj, 255)
        if comp is not None:
            iso[comp] = adj[comp]
        pdf.image_array(iso, w=140)
        for s in data["subs"]:
            if not s["active"]:
                continue
            pdf.line_text(f"- {s['label'] or s['hex']}: {s['pct']:.2f}% Area", size=10, bold=True)
            wts = s["params"]["weights"]
            pdf.line_text(f"  Weights(L:{wts[0]}, a:{wts[1]}, b:{wts[2]}) | Thr: {s['thr']}", size=8, color=120, h=5)
    pdf.add_page()
    pdf.heading("Data Audit Trail", size=14)
    pdf.ln(5)
    pdf.image_array(sess["raw_orig"], w=180)
    pdf.ln(5)
    pdf.image_array(adj, w=180)
    for k, v in sess["adjs"].items():
        pdf.line_text(f"  {k}: {v}", size=9)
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
