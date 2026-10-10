"""The color analysis pipeline: image -> valid pixels -> clusters -> label map.

Color statistics always come from every analyzed pixel at the analysis
resolution (the uploaded size, or smaller only if shrink_img < 1). The
working resolution (<= 2 MP by default) is used for previews and maps only;
see the README's working-resolution study for why.
"""
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from . import color as _color
from .io import Picture, fit_size, load_picture, resize_labels, resize_mask, resize_rgb
from .params import ColorParams

NOT_ANALYZED = 255  # label value of pixels outside the analyzed area

PREVIEW_MP = 2.0


@dataclass
class Analysis:
    params: ColorParams
    result: _color.ColorResult
    labels: np.ndarray            # (H, W) uint8 cluster index per pixel, NOT_ANALYZED outside
    picture: Picture              # the analyzed image (after shrink_img)
    valid: np.ndarray             # (H, W) bool analyzed pixels
    timings: dict = field(default_factory=dict)

    @property
    def clusters(self):
        return self.result.clusters

    @property
    def size(self):
        return self.picture.size

    def cluster_mask(self, index):
        return self.labels == index

    def preview(self, max_mp=PREVIEW_MP):
        """(rgb, labels, valid) at the working resolution."""
        (w, h), _ = fit_size(*self.size, max_mp)
        rgb = resize_rgb(self.picture.rgb, (w, h), self.picture.alpha)
        labels = resize_labels(self.labels, (w, h), self.result.k)
        return rgb, labels, resize_mask(self.valid, (w, h))


class _NullTimer:
    def __call__(self, name):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _Timings:
    """Records stage durations into a dict (and forwards to an optional outer timer)."""

    def __init__(self, outer=None):
        self.data = {}
        self.outer = outer

    def __call__(self, name):
        rec = self

        class _Stage:
            def __enter__(self):
                self.t = time.perf_counter()
                self.inner = rec.outer(name) if rec.outer else None
                if self.inner:
                    self.inner.__enter__()

            def __exit__(self, *exc):
                if self.inner:
                    self.inner.__exit__(*exc)
                rec.data[name] = rec.data.get(name, 0.0) + time.perf_counter() - self.t
        return _Stage()


def analyze_picture(pic, params, object_mask=None, timer=None):
    """Clusters the colors of `pic`. object_mask (bool, any size) limits the analysis to the object."""
    t = _Timings(timer)
    valid = pic.valid
    if object_mask is not None:
        valid = valid & resize_mask(np.asarray(object_mask, bool), pic.size)
    valid_flat = valid.reshape(-1)
    n_valid = int(np.count_nonzero(valid_flat))
    if n_valid == 0:
        raise ValueError("The provided image/mask contains no valid visible pixels to analyze.")
    with t("lab"):
        rgb_flat = pic.rgb.reshape(-1, 3)
        pixels = rgb_flat if n_valid == valid_flat.size else rgb_flat[valid_flat]
        hist = _color.color_histogram(pixels, keep_inverse=True)
        del pixels
        lab = _color.srgb_to_lab(hist.colors)
    with t("bins"):
        bins = _color.make_bins(lab, hist.counts, params.L_thresh, params.C_thresh, params.ab_step)
    with t("kmeans"):
        fit = _color.cluster_bins(bins, params.k, params.weights, params.random_seed)
        clusters = _color.build_clusters(bins, fit.labels, fit.k, hist.total)
        result = _color.ColorResult(k_requested=params.k, clusters=clusters, bins=bins, bin_labels=fit.labels,
                                    color_labels=fit.labels[bins.color_to_bin], total=hist.total,
                                    features=fit.features, warnings=fit.notes)
    with t("labels"):
        color_cluster = result.color_labels.astype(np.uint8)
        if n_valid == valid_flat.size:
            labels = color_cluster[hist.inverse]
        else:
            labels = np.full(valid_flat.size, NOT_ANALYZED, np.uint8)
            labels[valid_flat] = color_cluster[hist.inverse]
        labels = labels.reshape(valid.shape)
    return Analysis(params=params, result=result, labels=labels, picture=pic, valid=valid, timings=t.data)


def run_analysis(src, params, object_mask=None, timer=None):
    """Loads an image file/bytes and analyzes it."""
    t = _Timings(timer)
    with t("load"):
        pic = load_picture(src, shrink_img=params.shrink_img)
    an = analyze_picture(pic, params, object_mask=object_mask, timer=timer)
    an.timings = {**t.data, **an.timings}
    return an


def bench_pipeline(path, k=5, timer=None, full_res=False):
    """What the results page needs, timed in the same stages bench.py uses for the legacy engine."""
    from .io import encode_jpeg
    from .render import label_map_png, palette
    params = ColorParams(k=k)
    timer = timer or _NullTimer()
    with timer("load"):
        pic = load_picture(path, shrink_img=params.shrink_img)
    an = analyze_picture(pic, params, timer=_StageRename(timer, {"labels": "render"}))
    with timer("render"):
        rgb, labels, _ = an.preview(0 if full_res else PREVIEW_MP)
        encode_jpeg(rgb)
        label_map_png(labels)
        palette(an.result)
    return {c.label: round(c.percent, 2) for c in an.clusters}


class _StageRename:
    def __init__(self, timer, mapping):
        self.timer, self.mapping = timer, mapping

    def __call__(self, name):
        return self.timer(self.mapping.get(name, name))
