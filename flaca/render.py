"""Server-side rendering: label maps, palettes and matplotlib figures.

Figures use matplotlib's object API (matplotlib.figure.Figure), never pyplot,
so rendering is thread-safe and leaves no global state behind. They are only
needed for downloads and the PDF report; the web pages draw their own charts.
"""
import io

import numpy as np
from matplotlib import colormaps
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Patch, Polygon
from scipy.spatial import ConvexHull

from .io import encode_png


def fig_to_png(fig, dpi=100):
    FigureCanvasAgg(fig)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=dpi)
    return buf.getvalue()


def label_map_png(labels):
    """uint8 label map as a grayscale PNG: pixel value = cluster index, 255 = not analyzed."""
    return encode_png(np.ascontiguousarray(labels, dtype=np.uint8))


def palette(result):
    """Cluster palette as JSON-friendly dicts."""
    return [{"index": c.index, "label": c.label, "name": c.name, "munsell": c.munsell, "hex": c.hex,
             "rgb": list(c.rgb), "lab": [round(v, 3) for v in c.lab], "count": c.count,
             "percent": c.percent} for c in result.clusters]


def bins_payload(bins, bin_labels, top_n_chroma=None, top_n_achro=None, default_chroma=3000, default_achro=1500):
    """Columnar bin data for the browser charts: the most populated bins of each group."""
    idx_chr = _top(np.flatnonzero(~bins.is_achro), bins.counts, top_n_chroma or default_chroma)
    idx_ach = _top(np.flatnonzero(bins.is_achro), bins.counts, top_n_achro or default_achro)
    idx = np.concatenate([idx_chr, idx_ach]).astype(np.int64)
    return {"a": np.round(bins.a[idx], 2).tolist(), "b": np.round(bins.b[idx], 2).tolist(),
            "L": np.round(bins.L[idx], 2).tolist(), "C": np.round(bins.C[idx], 2).tolist(),
            "n": bins.counts[idx].tolist(), "k": bin_labels[idx].tolist(),
            "achro": bins.is_achro[idx].astype(int).tolist(),
            "rgb": ["#%02x%02x%02x" % tuple(c) for c in bins.rgb[idx]],
            "shown": int(len(idx)), "total": int(bins.n)}


def _marker_sizes(counts, point_size=12, size_mode="sqrt"):
    c = np.maximum(counts, 1).astype(np.float64)
    if size_mode == "linear":
        return point_size * c * (np.sqrt(c.max()) / c.max())
    if size_mode == "log":
        return point_size * np.log1p(c) * (np.sqrt(c.max()) / np.log1p(c.max()))
    if size_mode == "const":
        return np.full_like(c, point_size * 4.0)
    return point_size * np.sqrt(c)


def _top(indices, counts, n):
    if n is None or n <= 0 or len(indices) <= n:
        return indices
    return indices[np.argsort(counts[indices])[::-1][:n]]


def _hulls(ax, bins, bin_labels, k, subset, x, y, cmap):
    for c in range(k):
        rel = np.intersect1d(np.flatnonzero(bin_labels == c), subset)
        if len(rel) < 3:
            continue
        pts = np.column_stack([x[rel], y[rel]])
        try:
            hull = ConvexHull(pts)
        except Exception:  # collinear points
            continue
        color = cmap(c)
        ax.add_patch(Polygon(pts[hull.vertices], closed=True, edgecolor=color, facecolor=color,
                             alpha=0.15, linewidth=2))


def fig_panels(bins, bin_labels=None, k=0, title_suffix="", point_size=12, size_mode="sqrt",
               top_n_chroma=None, top_n_achro=None, legend=None):
    """The two bin scatter panels: chromatic bins in (a*, b*) and achromatic bins in (L*, C).

    legend: optional [(cluster index, label), ...] (default C1..Ck)."""
    fig = Figure(figsize=(14, 7))
    axes = fig.subplots(1, 2)
    idx_chr = _top(np.flatnonzero(~bins.is_achro), bins.counts, top_n_chroma)
    idx_ach = _top(np.flatnonzero(bins.is_achro), bins.counts, top_n_achro)
    sizes = _marker_sizes(bins.counts, point_size, size_mode)
    cmap = colormaps["tab10"].resampled(max(k, 1))
    highlight = bin_labels is not None and k > 0

    ax = axes[0]
    if len(idx_chr):
        ax.scatter(bins.a[idx_chr], bins.b[idx_chr], c=bins.rgb[idx_chr] / 255.0, s=sizes[idx_chr], marker="s",
                   edgecolors="none", alpha=0.9)
        if highlight:
            _hulls(ax, bins, bin_labels, k, idx_chr, bins.a, bins.b, cmap)
    ax.set_title(f"Chromatic (a*, b*) {title_suffix}")
    ax.set_aspect("equal")
    ax.axis("off")

    ax = axes[1]
    if len(idx_ach):
        ax.scatter(bins.L[idx_ach], bins.C[idx_ach], c=bins.rgb[idx_ach] / 255.0, s=sizes[idx_ach], marker="s",
                   edgecolors="none", alpha=0.9)
        if highlight:
            _hulls(ax, bins, bin_labels, k, idx_ach, bins.L, bins.C, cmap)
    ax.set_title(f"Achromatic (L*, C) {title_suffix}")
    ax.axis("off")
    if highlight:
        entries = legend or [(i, f"C{i + 1}") for i in range(k)]
        handles = [Patch(facecolor=cmap(i), edgecolor="none", label=lab) for i, lab in entries]
        ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, title="Clusters")
    fig.tight_layout()
    return fig


def fig_pie(counts, colors, labels, percents, title="Cluster Distribution", min_percent=0.5, show_labels=True):
    """Pie chart; colors are (n, 3) uint8. Sorted largest first, like before v2."""
    fig = Figure(figsize=(8, 8))
    ax = fig.subplots()
    order = np.argsort(np.asarray(counts))[::-1]
    counts = np.asarray(counts)[order]
    if len(counts) == 0 or counts.sum() == 0:
        return fig
    colors = np.asarray(colors)[order] / 255.0
    labels = [labels[i] for i in order]
    percents = np.asarray(percents)[order]
    wedges, _ = ax.pie(counts, colors=colors, startangle=90, counterclock=False,
                       wedgeprops=dict(width=1, edgecolor="white", linewidth=0.5))
    if show_labels:
        for w, p, lab in zip(wedges, percents, labels):
            if p < min_percent:
                continue
            ang = (w.theta2 + w.theta1) / 2.0
            y, x = np.sin(np.deg2rad(ang)), np.cos(np.deg2rad(ang))
            ax.annotate(f"{lab}\n{p:.1f}%", xy=(x, y), xytext=(1.15 * x, 1.15 * y), ha="left" if x > 0 else "right",
                        va="center", arrowprops=dict(arrowstyle="-", color="0.5"))
    ax.set_title(title)
    fig.tight_layout()
    return fig


def fig_cluster_pie(result, show_labels=True):
    cl = result.clusters
    return fig_pie([c.count for c in cl], [c.rgb for c in cl], [c.label for c in cl], [c.percent for c in cl],
                   show_labels=show_labels)


def fig_bin_pie(bins, total, show_labels=True):
    return fig_pie(bins.counts, bins.rgb, list(bins.names), bins.counts / max(total, 1) * 100,
                   title="Bin Distribution", show_labels=show_labels)


def highlight_image(rgb, mask, dim=0.15):
    """The image with everything outside `mask` darkened (the pre-v2 'highlight' view)."""
    out = (rgb * dim).astype(np.uint8)
    out[mask] = rgb[mask]
    return out


def fig_image(img, title=""):
    fig = Figure(figsize=(6, 6))
    ax = fig.subplots()
    ax.imshow(img)
    ax.set_title(title)
    ax.axis("off")
    return fig
