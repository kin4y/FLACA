"""Compatibility layer: the pre-v2 engine API (AnalysisConfig, ColorSegmenter,
ColorVisualizer, k_color_analysis, visualize_color_cluster) on top of the
flaca package. Results are identical to the pre-v2 engine (see the golden
tests); new code should use flaca.pipeline / flaca.color directly.

Differences from before v2:
- Nothing calls pyplot: the visualizer returns matplotlib Figures (they display
  in Jupyter) and also collects them in `segmenter.figures`.
- When the image has fewer color bins than k, run_clustering no longer changes
  cfg.n_clusters. The k actually used is `segmenter.n_clusters` and the message
  is in `segmenter.warnings` (and emitted as a Python warning).
- Per-pixel Lab arrays (lab_flat, L, a, b, C) are computed on first access.
- k_color_analysis's default thresholds are the documented L_thresh=10,
  C_thresh=6 (they were 30 / 0.1); AnalysisConfig always used 10 / 6.
"""
import warnings as _warnings
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
from PIL import Image

from flaca import color as _color
from flaca import render as _render
from flaca.io import load_picture, open_image
from flaca.params import C_THRESH, L_THRESH

__all__ = ["AnalysisConfig", "ColorSegmenter", "ColorVisualizer", "k_color_analysis", "visualize_color_cluster"]


@dataclass
class AnalysisConfig:
    """Configuration for color segmentation."""
    L_thresh: float = L_THRESH
    C_thresh: float = C_THRESH
    ab_step: float = 1.0
    shrink_img: float = 1.0
    n_clusters: int = 4
    random_state: int = 42
    # Feature weights for clustering: > 0 = used, 0 = ignored
    cluster_features: Dict[str, float] = field(default_factory=lambda: {'a': 1.0, 'b': 1.0})


class ColorSegmenter:
    """Loads an image (alpha > 0 = analyzed), bins its colors in CIELab and clusters the bins."""

    def __init__(self, config: AnalysisConfig, image_path: Optional[str] = None, raw_rgb: Optional[np.ndarray] = None):
        self.cfg = config
        if raw_rgb is not None:
            self.image_path = "3D_Point_Cloud"
            self.full_rgb_flat = np.asarray(raw_rgb, dtype=np.uint8).reshape(-1, 3)
            self.original_shape = (self.full_rgb_flat.shape[0], 1)
            self.is_3d = True
            self.valid_mask = np.ones(self.full_rgb_flat.shape[0], dtype=bool)
        elif image_path is not None:
            self.image_path = image_path
            pic = load_picture(image_path, shrink_img=config.shrink_img)
            self.full_rgb_flat = pic.rgb.reshape(-1, 3)
            self.original_shape = pic.rgb.shape[:2]
            self.valid_mask = pic.valid.reshape(-1)
            self.is_3d = False
        else:
            raise ValueError("Must provide either image_path or raw_rgb.")

        self.rgb_flat = self.full_rgb_flat[self.valid_mask]
        self.total_valid_pixels = self.rgb_flat.shape[0]
        if self.total_valid_pixels == 0:
            raise ValueError("The provided image/mask contains no valid visible pixels to analyze.")

        self._hist = _color.color_histogram(self.rgb_flat, keep_inverse=True)
        self._color_lab = _color.srgb_to_lab(self._hist.colors)
        self._bins = _color.make_bins(self._color_lab, self._hist.counts, config.L_thresh, config.C_thresh,
                                      config.ab_step)
        b = self._bins
        self.unique_keys = b.keys
        self.n_bins = b.n
        self.bin_counts = b.counts
        self.bin_L, self.bin_a, self.bin_b, self.bin_C = b.L, b.a, b.b, b.C
        self.bin_lab = b.lab
        self.bin_rgb = b.rgb
        self.bin_is_achro = b.is_achro
        self.bin_names = b.names

        self.cluster_labels: Optional[np.ndarray] = None
        self.cluster_centers: Optional[np.ndarray] = None
        self.clusters: Dict[int, Dict[str, Any]] = {}
        self.n_clusters: Optional[int] = None
        self.warnings = []
        self.figures = []

    # Per-pixel values (valid pixels only), computed on demand to save memory
    @property
    def pixel_to_bin_idx(self):
        return self._bins.color_to_bin[self._hist.inverse]

    @property
    def lab_flat(self):
        return self._color_lab[self._hist.inverse]

    @property
    def L(self):
        return self._color_lab[self._hist.inverse, 0]

    @property
    def a(self):
        return self._color_lab[self._hist.inverse, 1]

    @property
    def b(self):
        return self._color_lab[self._hist.inverse, 2]

    @property
    def C(self):
        return np.hypot(self.a, self.b)

    @property
    def is_achro(self):
        return self._bins.is_achro[self.pixel_to_bin_idx]

    @property
    def is_chroma(self):
        return ~self.is_achro

    def run_clustering(self) -> None:
        fit = _color.cluster_bins(self._bins, self.cfg.n_clusters, self.cfg.cluster_features, self.cfg.random_state)
        for note in fit.notes:
            _warnings.warn(note, stacklevel=2)
        self.warnings = fit.notes
        self.n_clusters = fit.k
        self.cluster_labels = fit.labels
        self.cluster_centers = fit.centers
        self._clusters = _color.build_clusters(self._bins, fit.labels, fit.k, self.total_valid_pixels)
        self.clusters = {c.index: {
            'label': c.label, 'count': c.count, 'percent': c.percent, 'rgb': np.array(c.rgb, dtype=np.uint8),
            'lab': c.lab, 'member_bins': self.bin_names[c.bins].tolist(), 'member_indices': c.bins,
        } for c in self._clusters}

    def get_cluster_mask(self, cluster_id_or_label: Union[int, str]) -> Dict[str, Any]:
        target_id = -1
        if isinstance(cluster_id_or_label, str):
            for k, v in self.clusters.items():
                if v['label'] == cluster_id_or_label:
                    target_id = k
                    break
        else:
            target_id = cluster_id_or_label
        if target_id not in self.clusters:
            raise KeyError(f"Cluster {cluster_id_or_label} not found.")

        color_is_target = self.cluster_labels[self._bins.color_to_bin] == target_id
        full = np.zeros(self.full_rgb_flat.shape[0], dtype=bool)
        full[self.valid_mask] = color_is_target[self._hist.inverse]
        mask = full if self.is_3d else full.reshape(self.original_shape)
        c = self.clusters[target_id]
        return {'mask': mask, 'count': c['count'], 'percent': c['percent'], 'rgb': c['rgb']}


class ColorVisualizer:
    """Builds the pre-v2 plots as matplotlib Figures (returned and kept in seg.figures)."""

    def __init__(self, segmenter: ColorSegmenter):
        self.seg = segmenter

    def _keep(self, fig):
        self.seg.figures.append(fig)
        return fig

    def plot_panels(self, highlight_clusters: bool = True, title_suffix: str = ""):
        s = self.seg
        hl = highlight_clusters and s.cluster_labels is not None
        return self._keep(_render.fig_panels(s._bins, s.cluster_labels if hl else None, s.n_clusters if hl else 0,
                                             title_suffix=title_suffix))

    def plot_pie(self, by: str = 'cluster', min_percent: float = 0.5):
        s = self.seg
        if by == 'cluster':
            cl = s._clusters
            return self._keep(_render.fig_pie([c.count for c in cl], [c.rgb for c in cl], [c.label for c in cl],
                                              [c.percent for c in cl], min_percent=min_percent))
        return self._keep(_render.fig_bin_pie(s._bins, s.total_valid_pixels))

    def visualize_mask(self, mask: np.ndarray, title: str = "Mask"):
        if self.seg.is_3d:
            return None
        img = self.seg.full_rgb_flat.reshape(self.seg.original_shape + (3,))
        return self._keep(_render.fig_image(_render.highlight_image(img, mask), title))


def k_color_analysis(
    ref_image: Optional[str] = None,
    raw_rgb: Optional[np.ndarray] = None,
    k: int = 5,
    L_thresh: float = L_THRESH,
    C_thresh: float = C_THRESH,
    ab_step: float = 1.0,
    cluster_features: Dict[str, float] = None,
    point_size: int = 12,
    size_mode: str = 'sqrt',
    top_n_chroma: Optional[int] = None,
    top_n_achro: Optional[int] = None,
    pie_show_labels: bool = True,
    show_input: bool = True,
    show_plots_initial: bool = False,
    show_plots_final: bool = True,
    random_seed: int = 42,
    shrink_img: float = 1.0
) -> Tuple[ColorSegmenter, Any]:
    """Runs the full analysis; the plots it used to show are in `seg.figures`."""
    if cluster_features is None:
        cluster_features = {'a': 1.0, 'b': 1.0}
    cfg = AnalysisConfig(L_thresh=L_thresh, C_thresh=C_thresh, ab_step=ab_step, shrink_img=shrink_img,
                         n_clusters=k, random_state=random_seed, cluster_features=cluster_features)
    seg = ColorSegmenter(config=cfg, image_path=ref_image, raw_rgb=raw_rgb)
    viz = ColorVisualizer(seg)

    if show_input and not seg.is_3d:
        viz._keep(_render.fig_image(np.asarray(open_image(ref_image)), "Input Image"))
    if show_plots_initial:
        viz.plot_panels(highlight_clusters=False, title_suffix="(Bins)")
        viz.plot_pie(by='bin')
    seg.run_clustering()
    if show_plots_final:
        viz.plot_panels(highlight_clusters=True, title_suffix="(Clustered)")
        viz.plot_pie(by='cluster')

    return_img = None
    if not seg.is_3d:
        return_img = open_image(ref_image)
        if shrink_img != 1.0:
            w, h = return_img.size
            return_img = return_img.resize((max(1, int(w * shrink_img)), max(1, int(h * shrink_img))))
    return seg, return_img


def visualize_color_cluster(image: np.ndarray, cluster: str, bundle: Any, visualization: str = 'highlight'):
    """Returns a Figure with the cluster highlighted ('highlight') or as a black/white mask ('mask')."""
    if not isinstance(bundle, ColorSegmenter):
        print("Error: Bundle is not a ColorSegmenter instance.")
        return None
    res = bundle.get_cluster_mask(cluster)
    viz = ColorVisualizer(bundle)
    if visualization == 'highlight':
        return viz.visualize_mask(res['mask'], title=f"Cluster {cluster}")
    if visualization == 'mask' and not bundle.is_3d:
        bw = np.repeat(np.where(res['mask'], 255, 0).astype(np.uint8)[..., None], 3, axis=2)
        return viz._keep(_render.fig_image(bw, f"Cluster {cluster}"))
    return None
