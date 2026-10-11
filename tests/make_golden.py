"""Writes the golden test images to tests/data/ and records the legacy engine's
results in tests/golden/golden.json.

The values come from tests/legacy_engine.py, a frozen copy of the engine before
the v2 redesign, so running this again reproduces the same file.

    python tests/make_golden.py
"""
import json
import os
import platform
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import legacy_engine as legacy  # noqa: E402
import synth  # noqa: E402
from golden_cases import CASES, DATA_DIR, GOLDEN_PATH, IMAGES, PARAM_SETS  # noqa: E402


def write_images():
    os.makedirs(DATA_DIR, exist_ok=True)
    Image.fromarray(synth.flat_two_color_alpha(), "RGBA").save(os.path.join(DATA_DIR, "flat_two_color_alpha.png"))
    Image.fromarray(synth.gradient()).save(os.path.join(DATA_DIR, "gradient.png"))
    Image.fromarray(synth.noise_stains()).save(os.path.join(DATA_DIR, "noise_stains.png"))
    sherd, _ = synth.sherd_photo()
    Image.fromarray(sherd).save(os.path.join(DATA_DIR, "sherd_photo.jpg"), quality=90)
    wall = synth.wall_photo_crop(os.path.join(ROOT, "media", "wall_painting_source.jpg"))
    Image.fromarray(wall).save(os.path.join(DATA_DIR, "wall_photo.png"))
    poly = [(60, 90), (300, 40), (480, 150), (510, 420), (430, 700), (220, 800), (70, 620), (30, 330)]
    cut = synth.cut_with_polygon(wall, poly, background=(255, 0, 0), alpha=True)
    Image.fromarray(cut, "RGBA").save(os.path.join(DATA_DIR, "wall_cut_alpha.png"))


def run_legacy(image_name, mode, p):
    path = os.path.join(DATA_DIR, image_name)
    if mode == "file":
        seg, _ = legacy.k_color_analysis(
            ref_image=path, k=p["k"], L_thresh=p["L_thresh"], C_thresh=p["C_thresh"], ab_step=p["ab_step"],
            cluster_features=dict(p["weights"]), show_input=False, show_plots_initial=False,
            show_plots_final=False, random_seed=p["seed"], shrink_img=p["shrink_img"])
    else:  # "raw_rgb": the annotator's cluster suggestions
        rgb = np.array(Image.open(path).convert("RGB")).reshape(-1, 3)
        cfg = legacy.AnalysisConfig(n_clusters=p["k"], L_thresh=p["L_thresh"], C_thresh=p["C_thresh"],
                                    ab_step=p["ab_step"], random_state=p["seed"],
                                    cluster_features=dict(p["weights"]))
        seg = legacy.ColorSegmenter(config=cfg, raw_rgb=rgb)
        seg.run_clustering()
    clusters = []
    for k in range(seg.cfg.n_clusters):
        c = seg.clusters[k]
        clusters.append({"label": c["label"], "count": int(c["count"]),
                         "percent": float(c["percent"]), "rgb": [int(v) for v in c["rgb"]]})
    return {"n_clusters": int(seg.cfg.n_clusters), "n_bins": int(seg.n_bins),
            "total_valid_pixels": int(seg.total_valid_pixels), "clusters": clusters}


def main():
    write_images()
    import sklearn, skimage
    out = {"meta": {"engine": "tests/legacy_engine.py (ColorClassifier_manual.py at a8e6bee)",
                    "python": platform.python_version(), "numpy": np.__version__,
                    "scikit-learn": sklearn.__version__, "scikit-image": skimage.__version__},
           "images": IMAGES, "param_sets": PARAM_SETS, "cases": {}}
    for case_id, (image_name, mode, pset) in CASES.items():
        res = run_legacy(image_name, mode, PARAM_SETS[pset])
        res.update({"image": image_name, "mode": mode, "param_set": pset})
        out["cases"][case_id] = res
        pct = ", ".join(f"{c['percent']:.2f}" for c in res["clusters"])
        print(f"{case_id:45s} k={res['n_clusters']} bins={res['n_bins']:6d}  [{pct}]")
    os.makedirs(os.path.dirname(GOLDEN_PATH), exist_ok=True)
    with open(GOLDEN_PATH, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", GOLDEN_PATH)


if __name__ == "__main__":
    main()
