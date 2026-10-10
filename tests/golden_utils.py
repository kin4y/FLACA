"""Compares cluster results with the golden values.

Acceptance rule: clusters are matched by Hungarian assignment on center
distance (CIEDE2000), then every matched cluster must stay within
PCT_TOL percentage points and DE_TOL (Delta E 2000) of its golden value.
"""
import json

import numpy as np
from scipy.optimize import linear_sum_assignment
from skimage.color import deltaE_ciede2000, rgb2lab

from golden_cases import GOLDEN_PATH

PCT_TOL = 0.5
DE_TOL = 2.0


def load_golden():
    with open(GOLDEN_PATH) as f:
        return json.load(f)


def _lab(rgb_list):
    arr = np.asarray(rgb_list, dtype=np.float64).reshape(-1, 1, 3) / 255.0
    return rgb2lab(arr).reshape(-1, 3)


def compare_clusters(golden, got, pct_tol=PCT_TOL, de_tol=DE_TOL):
    """golden/got: lists of {"percent": float, "rgb": [r, g, b]}. Returns a list of problems."""
    problems = []
    if len(golden) != len(got):
        return [f"cluster count {len(got)} != golden {len(golden)}"]
    lab_g, lab_n = _lab([c["rgb"] for c in golden]), _lab([c["rgb"] for c in got])
    cost = deltaE_ciede2000(lab_g[:, None, :], lab_n[None, :, :])
    rows, cols = linear_sum_assignment(cost)
    for i, j in zip(rows, cols):
        dp = abs(golden[i]["percent"] - got[j]["percent"])
        de = cost[i, j]
        if dp > pct_tol:
            problems.append(f"{golden[i]['label']}: percent {got[j]['percent']:.3f} vs golden "
                            f"{golden[i]['percent']:.3f} (diff {dp:.3f} pp)")
        if de >= de_tol:
            problems.append(f"{golden[i]['label']}: center {got[j]['rgb']} vs golden {golden[i]['rgb']} "
                            f"(dE00 {de:.2f})")
    return problems


def max_deviation(golden, got):
    """(max percentage-point difference, max dE00) after matching, for reporting."""
    lab_g, lab_n = _lab([c["rgb"] for c in golden]), _lab([c["rgb"] for c in got])
    cost = deltaE_ciede2000(lab_g[:, None, :], lab_n[None, :, :])
    rows, cols = linear_sum_assignment(cost)
    dp = max(abs(golden[i]["percent"] - got[j]["percent"]) for i, j in zip(rows, cols))
    return dp, float(cost[rows, cols].max())
