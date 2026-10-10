"""The golden test matrix: which image is analyzed with which parameters."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
GOLDEN_PATH = os.path.join(HERE, "golden", "golden.json")

IMAGES = [
    "flat_two_color_alpha.png",  # two flat colors, transparent background (k gets reduced)
    "gradient.png",              # continuous hue/saturation sweep
    "noise_stains.png",          # noisy surface with stains and specks
    "sherd_photo.jpg",           # procedural photo of a sherd on a grey card (JPEG)
    "wall_photo.png",            # real wall-painting photo
    "wall_cut_alpha.png",        # the same photo after a hard polygon cut (alpha)
]

_AB = {"a": 1.0, "b": 1.0}

PARAM_SETS = {
    # The web form's defaults before v2
    "web_default": dict(k=5, L_thresh=30.0, C_thresh=0.1, ab_step=1.0,
                        weights={"L": 0.0, "a": 1.0, "b": 1.0, "C": 0.0, "h": 0.0}, seed=42, shrink_img=1.0),
    # AnalysisConfig()'s defaults (also the method documentation's thresholds)
    "engine_default": dict(k=4, L_thresh=10.0, C_thresh=6.0, ab_step=1.0, weights=_AB, seed=42, shrink_img=1.0),
    # Every clustering feature switched on, coarser bins, other seed
    "all_features": dict(k=6, L_thresh=20.0, C_thresh=4.0, ab_step=2.0,
                         weights={"L": 0.5, "a": 1.0, "b": 1.0, "C": 0.5, "h": 0.3}, seed=7, shrink_img=1.0),
    "coarse_bins": dict(k=3, L_thresh=30.0, C_thresh=0.1, ab_step=4.0, weights=_AB, seed=42, shrink_img=1.0),
    # The legacy explicit downscale factor
    "shrink_half": dict(k=5, L_thresh=30.0, C_thresh=0.1, ab_step=1.0, weights=_AB, seed=42, shrink_img=0.5),
    # The annotator's "FLACA Clustering" panel defaults (raw RGB array input)
    "annotator_default": dict(k=5, L_thresh=10.0, C_thresh=6.0, ab_step=1.0, weights=_AB, seed=42, shrink_img=1.0),
}

FILE_SETS = ["web_default", "engine_default", "all_features", "coarse_bins", "shrink_half"]

CASES = {}
for _img in IMAGES:
    _stem = os.path.splitext(_img)[0]
    for _ps in FILE_SETS:
        CASES[f"{_stem}/{_ps}"] = (_img, "file", _ps)
    CASES[f"{_stem}/annotator_default"] = (_img, "raw_rgb", "annotator_default")
