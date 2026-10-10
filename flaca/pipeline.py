"""The color analysis pipeline: image -> valid pixels -> clusters -> label map.

Color statistics always come from every analyzed pixel at the analysis
resolution (the uploaded size, or smaller only if shrink_img < 1). The
working resolution (<= 2 MP by default) is used for previews and maps only;
see the README's working-resolution study for why.
"""
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from . import color as _color
from . import regions
from .cache import LRU, array_digest, file_digest, params_key
from .names import name_clusters
from .io import Picture, fit_size, load_picture, resize_labels, resize_mask, resize_rgb
from .params import ColorParams

NOT_ANALYZED = 255  # label value of pixels outside the analyzed area (see regions.py for the other codes)

PREVIEW_MP = 2.0


@dataclass
class Analysis:
    params: ColorParams
    result: _color.ColorResult
    labels: np.ndarray            # (H, W) uint8 cluster index per pixel, NOT_ANALYZED outside
    picture: Picture              # the analyzed image (after shrink_img)
    valid: np.ndarray             # (H, W) bool analyzed pixels
    timings: dict = field(default_factory=dict)
    region_pixels: int = 0          # pixels of the object (analyzed + excluded)
    excluded: dict = field(default_factory=dict)  # reason -> pixels left out
    has_outline: bool = False
    texture: Optional[object] = None  # texture.TextureResult when params.texture is on
    _previews: dict = field(default_factory=dict, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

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

    def preview_assets(self, max_mp=PREVIEW_MP):
        """{'width', 'height', 'jpeg', 'labels_png'} at the working resolution, computed once."""
        from .io import encode_jpeg
        from .render import label_map_png
        with self._lock:
            if max_mp not in self._previews:
                rgb, labels, _ = self.preview(max_mp)
                self._previews[max_mp] = {"width": rgb.shape[1], "height": rgb.shape[0], "labels": labels,
                                          "jpeg": encode_jpeg(rgb, 90), "labels_png": label_map_png(labels)}
            return self._previews[max_mp]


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


@dataclass
class Prepared:
    """Everything about an image that does not depend on the parameters: the decoded
    picture and the histogram of all its pixels' colors (with each pixel's color index)."""
    picture: Picture
    colors: np.ndarray    # (n, 3) uint8 unique colors of all pixels, sorted by RGB code
    lab: np.ndarray       # (n, 3) their Lab values
    inverse: np.ndarray   # (H*W,) int32 color index of every pixel
    digest: Optional[str] = None


def prepare(pic, digest=None, timer=None):
    t = _Timings(timer)
    with t("lab"):
        hist = _color.color_histogram(pic.rgb.reshape(-1, 3), keep_inverse=True)
        lab = _color.srgb_to_lab(hist.colors)
    return Prepared(pic, hist.colors, lab, hist.inverse, digest)


def _valid_mask(pic, object_mask):
    valid = pic.valid
    if object_mask is not None:
        valid = valid & resize_mask(np.asarray(object_mask, bool), pic.size)
    return valid


def analyze_prepared(prep, params, object_mask=None, timer=None):
    """Clusters the colors of the prepared image.

    object_mask (bool, any size) limits the analysis to the object; pixels outside
    get the label NOT_ANALYZED. The optional exclusions (edge ring, glare, shadow,
    dark/grey) and the speckle cleanup are applied when switched on in `params`.
    """
    t = _Timings(timer)
    pic = prep.picture
    has_outline = object_mask is not None or pic.alpha is not None
    region = _valid_mask(pic, object_mask)          # the object
    region_flat = region.reshape(-1)
    if not region_flat.any():
        raise ValueError("The provided image/mask contains no valid visible pixels to analyze.")

    # Pixels inside the object that are left out on request, with the reason as label code
    excl = None
    with t("exclusions"):
        if params.exclude_glare or params.exclude_shadow or params.exclude_achromatic:
            color_codes = regions.color_exclusions(prep.lab, params)
            if color_codes.any():
                excl = np.zeros(region_flat.size, np.uint8)
                excl[region_flat] = color_codes[prep.inverse[region_flat]]
        if params.exclude_edge_px > 0 and has_outline:
            ring = regions.edge_ring(region, params.exclude_edge_px).reshape(-1)
            if excl is None:
                excl = np.zeros(region_flat.size, np.uint8)
            excl[ring] = regions.EDGE
    valid_flat = region_flat if excl is None else (region_flat & (excl == 0))
    n_valid = int(np.count_nonzero(valid_flat))
    if n_valid == 0:
        raise ValueError("Every pixel of the object was excluded. Please relax the exclusion settings.")
    everything = n_valid == valid_flat.size

    with t("lab"):
        # Histogram of the analyzed pixels only: count every color, drop the absent ones
        inv = prep.inverse if everything else prep.inverse[valid_flat]
        counts = np.bincount(inv, minlength=len(prep.colors))
        present = counts > 0
        if present.all():
            lab, cnt, inv_valid = prep.lab, counts, inv
        else:
            remap = np.cumsum(present, dtype=np.int32) - 1
            lab, cnt = prep.lab[present], counts[present]
            inv_valid = remap[inv]
    with t("bins"):
        bins = _color.make_bins(lab, cnt.astype(np.int64), params.L_thresh, params.C_thresh, params.ab_step)
    with t("kmeans"):
        fit = _color.cluster_bins(bins, params.k, params.weights, params.random_seed,
                                  scaled_weights=params.scaled_weights)
        total = int(cnt.sum())
        clusters = _color.build_clusters(bins, fit.labels, fit.k, total)
        result = _color.ColorResult(k_requested=params.k, clusters=clusters, bins=bins, bin_labels=fit.labels,
                                    color_labels=fit.labels[bins.color_to_bin], total=total,
                                    features=fit.features, warnings=fit.notes)
    with t("labels"):
        color_cluster = result.color_labels.astype(np.uint8)
        if everything:
            labels = color_cluster[inv_valid]
        else:
            labels = np.full(valid_flat.size, NOT_ANALYZED, np.uint8)
            if excl is not None:
                labels[region_flat] = excl[region_flat]
            labels[valid_flat] = color_cluster[inv_valid]
        labels = labels.reshape(region.shape)
    if params.smooth_size:
        with t("smoothing"):
            sp, _ = regions.superpixels(pic.rgb, params.smooth_size)
            labels = regions.majority_smooth(labels, sp, result.k)
            _recenter(result, labels, prep)
    name_clusters(result)
    excluded = {}
    if excl is not None:
        codes, n = np.unique(excl[region_flat], return_counts=True)
        excluded = {regions.EXCLUSION_NAMES[int(c)]: int(m) for c, m in zip(codes, n) if c}
    tex = None
    if params.texture:
        with t("texture"):
            from . import texture as _texture
            key = (prep.digest, array_digest(object_mask), params.texture_size) if prep.digest else None
            tf = _texture.texture_features(pic.rgb, region, params.texture_size, key=key)
            tex = _texture.texture_groups(tf, params.texture_k, params.random_seed)
            if tex is not None:
                tex.cross = _texture.cross_table(labels, tex.labels_small, result.k, tex.k)
                col = np.asarray(tex.cross).sum(axis=0)
                for g in tex.groups:
                    g["percent"] = float(col[g["index"]] / max(col.sum(), 1) * 100)
    return Analysis(params=params, result=result, labels=labels, picture=pic,
                    valid=valid_flat.reshape(region.shape), timings=t.data, region_pixels=int(region_flat.sum()),
                    excluded=excluded, has_outline=has_outline, texture=tex)


def _recenter(result, labels, prep):
    """Counts, percentages and centers from a relabeled (smoothed) label map."""
    flat = labels.reshape(-1)
    ok = flat < 250
    k, n_colors = result.k, len(prep.colors)
    # pixels per (cluster, color): the centers are count-weighted means of the color Lab values
    key = flat[ok].astype(np.int64) * n_colors + prep.inverse[ok]
    per = np.bincount(key, minlength=k * n_colors).reshape(k, n_colors).astype(np.float64)
    del key
    counts = per.sum(axis=1)
    sums = per @ prep.lab
    total = int(counts.sum())
    for c in result.clusters:
        c.count = int(counts[c.index])
        c.percent = 100.0 * c.count / total if total else 0.0
        if c.count:
            c.lab = tuple(float(v) for v in sums[c.index] / counts[c.index])
            c.rgb = tuple(int(v) for v in _color.lab_to_srgb_u8(np.array([c.lab]))[0])
    result.total = total
    result.smoothed = True


def analyze_picture(pic, params, object_mask=None, timer=None):
    """Clusters the colors of `pic` (see analyze_prepared)."""
    return analyze_prepared(prepare(pic, timer=timer), params, object_mask, timer)


def run_analysis(src, params, object_mask=None, timer=None):
    """Loads an image file/bytes and analyzes it (no caching)."""
    t = _Timings(timer)
    with t("load"):
        pic = load_picture(src, shrink_img=params.shrink_img)
    an = analyze_picture(pic, params, object_mask=object_mask, timer=timer)
    an.timings = {**t.data, **an.timings}
    return an


# --------------------------------------------------------------------------------------
# Cached analysis for the web app
# --------------------------------------------------------------------------------------

_PREPARED = LRU(3)   # (file digest, shrink_img) -> Prepared
_RESULTS = LRU(8)    # (file digest, parameters, mask digest) -> Analysis (shared, read-only)


def get_prepared(picture, digest, shrink_img=1.0, timer=None):
    """The cached Prepared of an image (computed once per image and shrink factor)."""
    pkey = (digest, shrink_img)
    prep = _PREPARED.get(pkey)
    if prep is None:
        prep = _PREPARED.put(pkey, prepare(picture, digest, timer=timer))
    return prep


def cached_analysis(path, params, object_mask=None, digest=None, picture=None):
    """Like run_analysis for a file on disk, but the same image is decoded and histogrammed
    only once, and the same image + parameters + mask returns the cached Analysis.
    `picture` is the already decoded image (at shrink_img 1), if the caller has it.

    Returns (analysis, cache_hit). Treat the returned Analysis as read-only: it may be
    shared between sessions.
    """
    digest = digest or file_digest(path)
    key = (digest, params_key(params.to_dict()), array_digest(object_mask))
    hit = _RESULTS.get(key)
    if hit is not None:
        return hit, True
    t = _Timings()
    prep = _PREPARED.get((digest, params.shrink_img))
    if prep is None:
        if picture is None or params.shrink_img != 1.0:
            with t("load"):
                picture = load_picture(path, shrink_img=params.shrink_img)
        prep = get_prepared(picture, digest, params.shrink_img, timer=t)
    an = analyze_prepared(prep, params, object_mask, timer=t)
    an.timings = t.data
    return _RESULTS.put(key, an), False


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
