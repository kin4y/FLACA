"""Golden tests: the engine must reproduce the pre-v2 cluster results.

See golden_utils.py for the acceptance rule.
"""
import os

import numpy as np
import pytest
from PIL import Image

from golden_cases import CASES, DATA_DIR, PARAM_SETS
from golden_utils import compare_clusters, load_golden

import ColorClassifier_manual as ccm

GOLDEN = load_golden()


def run_public_api(image_name, mode, p):
    """Runs a case through the public engine API that the web app used before v2."""
    path = os.path.join(DATA_DIR, image_name)
    if mode == "file":
        seg, _ = ccm.k_color_analysis(
            ref_image=path, k=p["k"], L_thresh=p["L_thresh"], C_thresh=p["C_thresh"], ab_step=p["ab_step"],
            cluster_features=dict(p["weights"]), show_input=False, show_plots_initial=False,
            show_plots_final=False, random_seed=p["seed"], shrink_img=p["shrink_img"])
    else:
        rgb = np.array(Image.open(path).convert("RGB")).reshape(-1, 3)
        cfg = ccm.AnalysisConfig(n_clusters=p["k"], L_thresh=p["L_thresh"], C_thresh=p["C_thresh"],
                                 ab_step=p["ab_step"], random_state=p["seed"], cluster_features=dict(p["weights"]))
        seg = ccm.ColorSegmenter(config=cfg, raw_rgb=rgb)
        seg.run_clustering()
    return [{"label": c["label"], "percent": float(c["percent"]), "rgb": [int(v) for v in c["rgb"]]}
            for _, c in sorted(seg.clusters.items())], seg


@pytest.mark.parametrize("case_id", sorted(CASES))
def test_public_api_matches_golden(case_id):
    image_name, mode, pset = CASES[case_id]
    golden = GOLDEN["cases"][case_id]
    got, seg = run_public_api(image_name, mode, PARAM_SETS[pset])
    assert seg.total_valid_pixels == golden["total_valid_pixels"]
    problems = compare_clusters(golden["clusters"], got)
    assert not problems, f"{case_id}: " + "; ".join(problems)


def run_pipeline(image_name, mode, p):
    """Runs a case through the v2 pipeline API (flaca.pipeline / flaca.color)."""
    from flaca.color import analyze_histogram, color_histogram
    from flaca.params import ColorParams
    from flaca.pipeline import run_analysis
    w = {f"weight_{f}": p["weights"].get(f, 0.0) for f in ("L", "a", "b", "C", "h")}
    params = ColorParams(k=p["k"], L_thresh=p["L_thresh"], C_thresh=p["C_thresh"], ab_step=p["ab_step"],
                         random_seed=p["seed"], shrink_img=p["shrink_img"], **w)
    path = os.path.join(DATA_DIR, image_name)
    if mode == "file":
        result = run_analysis(path, params).result
    else:
        rgb = np.array(Image.open(path).convert("RGB")).reshape(-1, 3)
        result = analyze_histogram(color_histogram(rgb, keep_inverse=False), params)
    return [{"label": c.label, "percent": c.percent, "rgb": list(c.rgb)} for c in result.clusters], result


@pytest.mark.parametrize("case_id", sorted(CASES))
def test_pipeline_matches_golden(case_id):
    image_name, mode, pset = CASES[case_id]
    golden = GOLDEN["cases"][case_id]
    got, result = run_pipeline(image_name, mode, PARAM_SETS[pset])
    assert result.total == golden["total_valid_pixels"]
    assert result.bins.n == golden["n_bins"]
    problems = compare_clusters(golden["clusters"], got)
    assert not problems, f"{case_id}: " + "; ".join(problems)
