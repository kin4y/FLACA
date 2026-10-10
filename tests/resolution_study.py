"""Working-resolution study: does analyzing at <= 2 MP change the cluster percentages?

Runs the pre-v2 engine (tests/legacy_engine.py) on 12 MP photos at full
resolution and on area-downscaled copies (1, 2 and 4 MP), matches the clusters
(Hungarian on CIEDE2000 center distance) and prints the largest differences.
Images with alpha are downscaled with premultiplied alpha, so the hidden
background color cannot bleed into the object's edge pixels.

    python tests/resolution_study.py          # prints a Markdown table, writes golden/resolution_study.json
"""
import json
import os
import sys
import tempfile
import time

import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("MPLBACKEND", "Agg")

import legacy_engine as legacy  # noqa: E402
import synth  # noqa: E402
from golden_utils import max_deviation  # noqa: E402

W, H = 4000, 3000
SETS = {
    "web_default k=5": dict(k=5, L_thresh=30.0, C_thresh=0.1, weights={"a": 1.0, "b": 1.0}),
    "engine_default k=4": dict(k=4, L_thresh=10.0, C_thresh=6.0, weights={"a": 1.0, "b": 1.0}),
    "k=8, L+a+b": dict(k=8, L_thresh=10.0, C_thresh=6.0, weights={"L": 1.0, "a": 1.0, "b": 1.0}),
}


def downscale(arr, max_mp):
    """Area interpolation to at most max_mp megapixels; premultiplied alpha for RGBA."""
    h, w = arr.shape[:2]
    scale = min(1.0, (max_mp * 1e6 / (w * h)) ** 0.5)
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    if arr.shape[2] == 3:
        return cv2.resize(arr, size, interpolation=cv2.INTER_AREA)
    a = arr[..., 3].astype(np.float32) / 255.0
    pm = cv2.resize(arr[..., :3].astype(np.float32) * a[..., None], size, interpolation=cv2.INTER_AREA)
    a_d = cv2.resize(a, size, interpolation=cv2.INTER_AREA)
    rgb = np.clip(np.rint(pm / np.maximum(a_d, 1e-6)[..., None]), 0, 255).astype(np.uint8)
    # A downscaled pixel belongs to the object when at least half of it was covered
    alpha = np.where(a_d >= 0.5, 255, 0).astype(np.uint8)
    return np.dstack([rgb, alpha])


def analyze(path, p):
    seg, _ = legacy.k_color_analysis(ref_image=path, k=p["k"], L_thresh=p["L_thresh"], C_thresh=p["C_thresh"],
                                     ab_step=1.0, cluster_features=dict(p["weights"]), show_input=False,
                                     show_plots_final=False, random_seed=42, shrink_img=1.0)
    return [{"label": c["label"], "percent": float(c["percent"]), "rgb": [int(v) for v in c["rgb"]]}
            for _, c in sorted(seg.clusters.items())]


def scenarios():
    sherd, mask = synth.sherd_photo(W, H, seed=21)
    yield "sherd on grey card (whole image)", sherd
    # A hard cut along the true outline, exported like the polygon cutter does (red fill under alpha 0)
    cut = np.dstack([np.where(mask[..., None], sherd, np.uint8([255, 0, 0])),
                     np.where(mask, 255, 0).astype(np.uint8)])
    yield "sherd cut out, transparent background", cut
    yield "sherd cut out, flat red background", cut[..., :3].copy()
    del sherd, mask, cut
    yield "painted plaster (whole image)", synth.plaster_photo(W, H, seed=5)


def main():
    tmp = tempfile.mkdtemp()
    rows, out = [], []
    for name, arr in scenarios():
        full_path = os.path.join(tmp, "full.png")
        Image.fromarray(arr).save(full_path, compress_level=1)
        small = {}
        for mp in (1.0, 2.0, 4.0):
            small[mp] = os.path.join(tmp, f"small_{mp}.png")
            Image.fromarray(downscale(arr, mp)).save(small[mp])
        for set_name, p in SETS.items():
            t = time.time()
            ref = analyze(full_path, p)
            entry = {"scenario": name, "params": set_name, "full_res": ref, "deviation": {}}
            cells = []
            for mp, path in small.items():
                got = analyze(path, p)
                dp, de = max_deviation(ref, got)
                entry["deviation"][f"{mp:g} MP"] = {"max_pct_diff": round(dp, 3), "max_dE00": round(de, 3)}
                cells.append(f"{dp:.2f} pp / {de:.2f}")
            out.append(entry)
            rows.append(f"| {name} | {set_name} | " + " | ".join(cells) + " |")
            print(rows[-1], f"({time.time() - t:.0f} s)", flush=True)
    print("\n| Image (12 MP) | Parameters | 1 MP | 2 MP | 4 MP |\n|---|---|---|---|---|")
    print("\n".join(rows))
    with open(os.path.join(HERE, "golden", "resolution_study.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
