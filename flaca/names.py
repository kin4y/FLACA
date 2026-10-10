"""Human color names and approximate Munsell notations for cluster centers.

Both are the nearest entry (CIEDE2000) of a bundled table; nothing is fetched
from the network. The Munsell table (flaca/data/munsell.csv) comes from the
Munsell renotation data, see tools/make_munsell_table.py. A screen color cannot
replace a physical Munsell chart under controlled light: treat the notation as
an approximation.
"""
import csv
import os
from functools import lru_cache

import numpy as np
from skimage.color import deltaE_ciede2000

from .color import srgb_to_lab

# sRGB anchors for everyday names, chosen for archaeological surfaces
NAMED_COLORS = {
    "black": "#1c1c1c", "dark grey": "#4a4a4a", "grey": "#808080", "pale grey": "#c2c2c0", "white": "#f2f2ef",
    "slate grey": "#6c7a80", "greenish grey": "#8a9384", "cream": "#efe3c8", "beige": "#d8c7a4",
    "buff": "#d6b98c", "khaki": "#b4a27a", "light brown": "#b08562", "brown": "#7b5236",
    "dark brown": "#4b3221", "reddish brown": "#8e4630", "terracotta": "#b9603f", "rust": "#a3472b",
    "red": "#b52a24", "dark red": "#6e1b1b", "pink": "#e3a6a4", "orange": "#d97a2b", "ochre": "#c9962f",
    "yellow": "#e1c33f", "pale yellow": "#ece2a3", "olive": "#7d7a3a", "olive green": "#5f6b3a",
    "green": "#4e8a4c", "dark green": "#2e4a32", "turquoise": "#49a39b", "blue-green": "#3f7f7f",
    "light blue": "#8fb3cf", "blue": "#3d64a6", "dark blue": "#23365e", "purple": "#6c4b80",
}

_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "munsell.csv")


@lru_cache(maxsize=1)
def _named_table():
    names = list(NAMED_COLORS)
    rgb = np.array([[int(h[i:i + 2], 16) for i in (1, 3, 5)] for h in NAMED_COLORS.values()], np.uint8)
    return names, srgb_to_lab(rgb)


@lru_cache(maxsize=1)
def _munsell_table():
    notations, labs = [], []
    with open(_DATA) as f:
        rows = csv.reader(line for line in f if not line.startswith("#"))
        next(rows)
        for hue, value, chroma, L, a, b in rows:
            v, c = float(value), float(chroma)
            vs = f"{v:g}"
            notations.append(f"N {vs}/" if hue == "N" else f"{hue} {vs}/{c:g}")
            labs.append((float(L), float(a), float(b)))
    return notations, np.array(labs)


def _nearest(lab, table):
    names, labs = table
    d = deltaE_ciede2000(np.broadcast_to(np.asarray(lab, np.float64), labs.shape), labs)
    i = int(np.argmin(d))
    return names[i], float(d[i])


def color_name(lab):
    return _nearest(lab, _named_table())[0]


def munsell(lab):
    """(notation, CIEDE2000 distance to it), e.g. ('10YR 5/4', 1.3)."""
    return _nearest(lab, _munsell_table())


def name_clusters(result):
    """Names every cluster; clusters that get the same name are told apart by lightness."""
    named = [c for c in result.clusters if c.count > 0]
    for c in named:
        c.name = color_name(c.lab)
        c.munsell = munsell(c.lab)[0]
    groups = {}
    for c in named:
        groups.setdefault(c.name, []).append(c)
    for name, same in groups.items():
        if len(same) < 2:
            continue
        same.sort(key=lambda c: -c.lab[0])  # lightest first
        if len(same) == 2:
            quals = ["(lighter)", "(darker)"]
        elif len(same) == 3:
            quals = ["(lighter)", None, "(darker)"]
        else:
            quals = [str(i + 1) for i in range(len(same))]
        for c, q in zip(same, quals):
            if q is not None:
                c.name = f"{name} {q}"
    return result
