"""Daily report on one photo: what FLACA's current best analysis makes of it.

    python tools/daily_report.py --image wall.jpg --out report_dir/

Writes, into --out:
  01_original.jpg    the photo, about 1600 px
  02_colors.png      the color classes as a map with a legend; the
                     learned multiscale-context palette
                     (FLACA_MODELS_DIR/pixel-colour-context-v1, item
                     E-18) by default (item E-25) when its files are
                     present - persistence-cleaned, 0 off the cleaned
                     condition's intact paint - else the legacy learned
                     palette (FLACA_MODELS_DIR/pixel-colour-v1, item
                     E-10) when its files are present (items E-11/E-13)
                     - else the scene-aware engine classes;
                     --learned-colour forces the legacy palette,
                     --engine-colour the engine
  03_condition.png   the condition map; the learned tiled-DINOv2 model
                     (FLACA_MODELS_DIR/pixel-dino-v1, item E-17) by
                     default (item E-25) when its files are present
                     and its 16 channels can be computed - full-frame
                     probabilities cleaned with the frozen persistence
                     scales (flaca.topology) - else the legacy learned
                     pixel model (FLACA_MODELS_DIR/pixel-v1, item E-9)
                     when its files are present (items E-11/E-13) -
                     else the paint-loss-per-band engine
                     (flaca.condition); --learned-condition forces the
                     legacy pixel model, --engine-condition the engine
  04_shapes.png      the painted shapes (bands, scallops, figures, stucco-lost
                     edges) outlined on the photo (flaca.painted_shapes)
  05_geometry.png    an illumination estimate (large-scale lightness); wall plane and exclusions come later
  labels/            the scorer's contract maps (condition.png, colour.png),
                     at the 01_original.jpg size. colour.png: palette ids
                     1..5 on the adopted condition result's intact paint,
                     0 elsewhere (the learned palette by default: the
                     context model when present, item E-25, else the
                     legacy pixel-colour-v1, items E-10/E-11/E-13)
  report.pdf         all of it in FLACA's report style, with the shares per class
  metrics.json       shares per class, run time, peak memory

This is the BASELINE: the engine as it was when the agents started (2026-12-11). The agents replace the parts
with better ones; the file names and metrics.json keys stay, so the reports can be compared day by day.
"""
import argparse
import json
import os
import resource
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt  # noqa: E402
import cv2  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from flaca import (colour_context, condition, condition_autocontext,  # noqa: E402
                   condition_fusion, painted_shapes,  # noqa: E402
                   pixel_dino,  # noqa: E402
                   pixel_features, pixel_model, scene, topology, tomato_colour)
from flaca.io import load_picture, resize_rgb  # noqa: E402

DISPLAY_PX = 1600


def peak_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e6 if sys.platform == "darwin" else r / 1e3


def display_size(w, h):
    s = min(1.0, DISPLAY_PX / max(w, h))
    return int(round(w * s)), int(round(h * s))


def save_map(path, rgb_map, legend, title):
    """An image with a legend beside it, as PNG."""
    h, w = rgb_map.shape[:2]
    fig = plt.figure(figsize=(12, 12 * h / w * 0.82 + 0.6), dpi=110)
    ax = fig.add_axes([0.0, 0.0, 0.78, 0.95])
    ax.imshow(rgb_map)
    ax.set_axis_off()
    ax.set_title(title, fontsize=11)
    handles = [Patch(facecolor=np.array(c) / 255, edgecolor="0.4", label=l) for l, c in legend]
    fig.legend(handles=handles, loc="center right", fontsize=9, frameon=False)
    fig.savefig(path)
    plt.close(fig)


def condition_map(rgb, scene_res):
    """The condition map hook: paint loss per band (flaca.condition),
    reusing the scene step's wall mask, band detection and shading."""
    return condition.condition_map(rgb, scene_res)


CONDITION_CLASS_ORDER = (condition.INTACT, condition.LOSS, condition.DARK, condition.WHITE)


def contract_condition_grid(scene_res, cond_res):
    """The contract's condition.png from the engine result (see
    contract_labels): the flaca.condition classes mapped onto the
    contract ids, the stucco-lost strips as 4, bare plaster as 2."""
    cl = np.asarray(cond_res.labels)
    wall = np.asarray(scene_res.wall_mask, bool)
    h, w = cl.shape
    if wall.shape != (h, w):
        raise ValueError("scene wall mask does not match the condition labels")

    cond = np.zeros((h, w), np.uint8)
    cond[~wall] = 4                    # the stucco-lost strips: not mural
    cond[wall & (cl == condition.INTACT)] = 1
    cond[wall & (cl == condition.LOSS)] = 2
    cond[wall & (cl == condition.DARK)] = 3
    cond[wall & (cl == condition.WHITE)] = 3
    cond[wall & (cl == condition.BG)] = 2   # bare plaster the module does not map
    return cond


def contract_colour_grid(scene_res, intact):
    """The contract's colour.png: one id per scene class (1..N, in class
    order), written only where that class's pixels are intact; 0
    elsewhere. intact: (h, w) bool of the pixels the adopted condition
    result calls intact paint."""
    class_labels = np.asarray(scene_res.class_labels)
    colour = np.zeros(class_labels.shape, np.uint8)
    intact = np.asarray(intact, bool)
    for c in scene_res.classes:
        colour[(class_labels == c.index) & intact] = c.index + 1
    return colour


def _label_shares(cond, colour):
    """Per-id share of the frame in % for the two contract maps."""
    total = cond.shape[0] * cond.shape[1]
    return {
        "condition": {str(v): round(float((cond == v).sum()) / total * 100.0, 2)
                      for v in range(5)},
        "colour": {str(v): round(float((colour == v).sum()) / total * 100.0, 2)
                   for v in np.unique(colour) if v > 0},
    }


def contract_labels(scene_res, cond_res):
    """The scorer's contract label maps of the current engine, at the display
    size (the 01_original.jpg frame).

    condition.png, 8-bit, the contract's condition classes (0-4):
      1  intact paint (flaca.condition INTACT)
      2  paint loss (flaca.condition LOSS, plus the wall pixels the condition
          module does not map: bare plaster)
      3  stain / deposit (flaca.condition DARK or WHITE)
      4  not mural (the scene step's stucco-lost strips)
      0  anything else
    colour.png, 8-bit: one id per flaca.scene class (1..N, in class order),
    written only where that class's pixels are condition INTACT; 0 elsewhere.
    The excluded (stucco-lost) classes get an id in the sequence but no
    pixels: the paint is 100 % gone there, so nothing is INTACT.

    Returns (condition_grid, colour_grid, shares): uint8 grids of the label
    size, and the per-id share of the frame in % (condition: ids 0-4,
    colour: the ids present).
    """
    cond = contract_condition_grid(scene_res, cond_res)
    colour = contract_colour_grid(scene_res, np.asarray(cond_res.labels) == condition.INTACT)
    return cond, colour, _label_shares(cond, colour)


def learned_condition_labels(rgb, model=None, feats=None):
    """The learned pixel model's condition labels (the contract's
    condition.png, ids 1-4), or None when the model is not present, is
    stale or cannot be read: the flaca.condition engine below takes over
    (the item's automatic fallback).

    model: a loaded (classifier, spec) pair from pixel_model.load();
    loaded here when None, so the report's default path loads the
    classifier once and reuses it (review E-11-1 F2).
    The 43 per-pixel features are written to a memmap in a temp dir and
    predicted in row chunks, so the working set stays small (item E-9).
    feats: a precomputed (h, w, F) feature stack, shared with the colour
    layer (item E-10); computed in a temp memmap when None.
    Returns (labels uint8 grid, spec).
    """
    if model is None:
        model = pixel_model.load()
    if model is None:
        return None
    clf, spec = model
    if feats is None:
        with tempfile.TemporaryDirectory(prefix="flaca_pixel_") as td:
            feat_path = os.path.join(td, "features.mmap")
            pixel_features.write_features_mmap(rgb, feat_path)
            feats = pixel_features.read_features(feat_path, rgb.shape[:2])
    labels = pixel_model.predict_rows(clf, feats)
    size = int(spec.get("slic_size", 0))
    if size:
        labels = pixel_model.slic_cleanup(labels, rgb, size)
    return labels.astype(np.uint8), spec


def cleaned_condition_labels(clf, feats):
    """The learned condition grid with the frozen persistence cleanup
    (item E-13): the full-frame class probabilities (row-chunked) are
    cleaned at topology.TAU_CONDITION, so a pixel whose class was pruned
    is reassigned to the best surviving class instead of vanishing.
    Returns (labels uint8 grid, proba (h, w, C) float32, classes)."""
    proba = pixel_model.predict_proba_rows(clf, feats, clf.classes_)
    classes = [int(c) for c in clf.classes_]
    labels = topology.clean_layer(proba, classes, topology.TAU_CONDITION).astype(np.uint8)
    return labels, proba, classes


def dino_condition_labels(rgb, model=None, feats=None):
    """The tiled-DINOv2 condition labels (item E-17): the 59-feature
    model (the unchanged 43 flaca.pixel_features plus 16 streamed
    PCA channels, flaca.pixel_dino) predicted full-frame and cleaned
    with the SAME frozen persistence scale as the default learned
    condition (topology.TAU_CONDITION).

    model: a loaded (classifier, spec) from pixel_dino.dino_load();
    loaded here when None. feats: a shared (h, w, 43) feature stack,
    computed in a temp memmap when None and reused by the colour layer.
    The 16 dino channels are streamed to a temp memmap from the spec's
    train-only PCA (the 384-channel frame is never materialized).

    Returns (labels uint8 grid, proba (h, w, C) float32, classes, spec),
    or None when the model is absent/stale, or the 16 channels cannot
    be computed (no torch/weights, or the photo is shorter than one
    518 px tile on an axis): the caller then falls back to the
    previous default condition layer (the legacy pixel-v1 model when
    present, else the engine).
    """
    if model is None:
        model = pixel_dino.dino_load()
    if model is None:
        return None
    clf, dspec = model
    if feats is None:
        with tempfile.TemporaryDirectory(prefix="flaca_pixel_") as td:
            feat_path = os.path.join(td, "features.mmap")
            pixel_features.write_features_mmap(rgb, feat_path)
            feats = pixel_features.read_features(feat_path, rgb.shape[:2])
    h, w = rgb.shape[:2]
    if h < pixel_dino.TILE or w < pixel_dino.TILE:
        return None
    d = dspec["dino"]
    pca_mean = np.asarray(d["pca_mean"], np.float64)
    pca_comp = np.asarray(d["pca_components"], np.float64)
    with tempfile.TemporaryDirectory(prefix="flaca_dino_") as td:
        dino_path = os.path.join(td, "dino.mmap")
        if pixel_dino.compute_dino_channels(rgb, pca_mean, pca_comp, dino_path) is None:
            return None
        dino_stack = pixel_dino.read_dino(dino_path, (h, w))
        proba = pixel_dino.predict_proba_rows(clf, feats, dino_stack, clf.classes_)
    classes = [int(c) for c in clf.classes_]
    labels = topology.clean_layer(proba, classes, topology.TAU_CONDITION).astype(np.uint8)
    return labels, proba, classes, dspec


def fusion_condition_labels(rgb, model=None, feats=None, cond_model=None, dino_model=None):
    """The stacked-generalization condition labels (item E-20): the
    existing all-TRAIN base models (pixel-v1 and pixel-dino-v1, pinned
    byte-identical by the fusion spec) each predict their four-class
    probabilities over the whole frame; the fixed class-balanced
    logistic meta-model (FLACA_MODELS_DIR/condition-fusion-v1, trained
    on out-of-fold probabilities only) fuses the eight channels, and
    the result is cleaned with the SAME frozen persistence scale as the
    default learned condition (topology.TAU_CONDITION). The colour
    layer is untouched: the unchanged pixel-colour-v1 palette is
    applied only after this adopted condition (the existing E-13
    branch).

    model: a loaded (meta classifier, spec) pair from
    condition_fusion.fusion_load(); loaded here when None.
    cond_model / dino_model: the loaded base models, reused from the
    report's own loads when given (review E-11-1 F2: load once).
    feats: a shared (h, w, 43) feature stack, computed in a temp
    memmap when None and reused by the colour layer.

    Returns (labels uint8 grid, proba (h, w, 4) float32, classes,
    spec), or None when the fusion model is absent/stale, a pinned
    base model is absent or stale, a base model's classes are not 1-4
    in order, or the 16 tiled DINO channels cannot be computed (no
    torch/weights, photo shorter than one 518 px tile): the caller
    then uses the default condition layer, keeping the unflagged
    report byte-identical.
    """
    if model is None:
        model = condition_fusion.fusion_load()
    if model is None:
        return None
    meta, fspec = model
    if cond_model is None:
        cond_model = pixel_model.load()
    if dino_model is None:
        dino_model = pixel_dino.dino_load()
    if cond_model is None or dino_model is None:
        return None
    clf_p, _ = cond_model
    clf_d, dspec = dino_model
    if feats is None:
        with tempfile.TemporaryDirectory(prefix="flaca_pixel_") as td:
            feat_path = os.path.join(td, "features.mmap")
            pixel_features.write_features_mmap(rgb, feat_path)
            feats = pixel_features.read_features(feat_path, rgb.shape[:2])
    h, w = rgb.shape[:2]
    if h < pixel_dino.TILE or w < pixel_dino.TILE:
        return None
    if (list(np.asarray(clf_p.classes_).tolist()) != list(condition_fusion.META_CLASSES)
            or list(np.asarray(clf_d.classes_).tolist()) != list(condition_fusion.META_CLASSES)):
        return None
    p1 = pixel_model.predict_proba_rows(clf_p, feats, list(condition_fusion.META_CLASSES))
    d = dspec["dino"]
    pca_mean = np.asarray(d["pca_mean"], np.float64)
    pca_comp = np.asarray(d["pca_components"], np.float64)
    with tempfile.TemporaryDirectory(prefix="flaca_dino_") as td:
        dino_path = os.path.join(td, "dino.mmap")
        if pixel_dino.compute_dino_channels(rgb, pca_mean, pca_comp, dino_path) is None:
            return None
        dino_stack = pixel_dino.read_dino(dino_path, (h, w))
        p2 = pixel_dino.predict_proba_rows(clf_d, feats, dino_stack,
                                           list(condition_fusion.META_CLASSES))
    proba = condition_fusion.predict_proba_rows(meta, p1, p2)
    classes = [int(c) for c in condition_fusion.META_CLASSES]
    labels = topology.clean_layer(proba, classes, topology.TAU_CONDITION).astype(np.uint8)
    return labels, proba, classes, fspec


def stain_fusion_condition_labels(rgb, model=None, feats=None, cond_model=None, dino_model=None):
    """The stain-gated fusion condition labels (item E-26): the two
    EXISTING pinned models are each inferred ONCE - pixel-dino-v1's
    four-class probabilities (the DINO base) and the E-20 fused
    probabilities (the pixel-v1 + pixel-dino-v1 channels through the
    condition-fusion-v1 meta, whose spec pins both bases
    byte-identical) - and then ONLY the DINO grid's stain/deposit
    channel is replaced by the fused grid's stain channel
    (flaca.condition_fusion.stain_fuse), which renormalizes every row
    and keeps DINO's relative intact / loss / not-mural probabilities.
    The hypothesis: the full E-20 fusion's demonstrated stain residual
    (0.617 holdout IoU) applied to one probability channel may recover
    the black plastic / rust deposits without the all-class meta
    decision's cost to DINO's worn-paint and frieze boundaries (loss
    0.916). The result is cleaned with the SAME frozen persistence
    scale as the default learned condition (topology.TAU_CONDITION).
    The colour layer is untouched: the unchanged default palette
    (pixel-colour-context-v1, item E-25) applies only after this
    adopted condition.

    model: a loaded (meta classifier, spec) pair from
    condition_fusion.fusion_load(); loaded here when None.
    cond_model / dino_model: the loaded base models, reused from the
    report's own loads when given (load once). The DINO base's
    probability grid is computed once and serves BOTH as the grid whose
    stain channel is replaced and as the fusion's second channel, so
    the base inference counts are the dino run's plus exactly the
    pixel and meta inferences the fused probabilities need.
    feats: a shared (h, w, 43) feature stack, computed in a temp
    memmap when None and reused by the colour layer.

    Returns (labels uint8 grid, proba (h, w, 4) float32, classes,
    spec), or None when the fusion model is absent/stale, a pinned
    base model is absent or stale, a base model's classes are not 1-4
    in order, or the 16 tiled DINO channels cannot be computed (no
    torch/weights, photo shorter than one 518 px tile): the caller
    then uses the next condition layer, keeping the unflagged report
    byte-identical.
    """
    if model is None:
        model = condition_fusion.fusion_load()
    if model is None:
        return None
    meta, fspec = model
    if cond_model is None:
        cond_model = pixel_model.load()
    if dino_model is None:
        dino_model = pixel_dino.dino_load()
    if cond_model is None or dino_model is None:
        return None
    clf_p, _ = cond_model
    clf_d, dspec = dino_model
    if feats is None:
        with tempfile.TemporaryDirectory(prefix="flaca_pixel_") as td:
            feat_path = os.path.join(td, "features.mmap")
            pixel_features.write_features_mmap(rgb, feat_path)
            feats = pixel_features.read_features(feat_path, rgb.shape[:2])
    h, w = rgb.shape[:2]
    if h < pixel_dino.TILE or w < pixel_dino.TILE:
        return None
    if (list(np.asarray(clf_p.classes_).tolist()) != list(condition_fusion.META_CLASSES)
            or list(np.asarray(clf_d.classes_).tolist()) != list(condition_fusion.META_CLASSES)):
        return None
    p1 = pixel_model.predict_proba_rows(clf_p, feats, list(condition_fusion.META_CLASSES))
    d = dspec["dino"]
    pca_mean = np.asarray(d["pca_mean"], np.float64)
    pca_comp = np.asarray(d["pca_components"], np.float64)
    with tempfile.TemporaryDirectory(prefix="flaca_dino_") as td:
        dino_path = os.path.join(td, "dino.mmap")
        if pixel_dino.compute_dino_channels(rgb, pca_mean, pca_comp, dino_path) is None:
            return None
        dino_stack = pixel_dino.read_dino(dino_path, (h, w))
        p2 = pixel_dino.predict_proba_rows(clf_d, feats, dino_stack,
                                           list(condition_fusion.META_CLASSES))
    p_fused = condition_fusion.predict_proba_rows(meta, p1, p2)
    proba = condition_fusion.stain_fuse(p2, p_fused)
    classes = [int(c) for c in condition_fusion.META_CLASSES]
    labels = topology.clean_layer(proba, classes, topology.TAU_CONDITION).astype(np.uint8)
    return labels, proba, classes, fspec


def autocontext_condition_labels(rgb, model=None, feats=None, cond_model=None, dino_model=None):
    """The learned spatial auto-context condition labels (item E-22):
    the existing all-TRAIN base models (pixel-v1 and pixel-dino-v1,
    pinned byte-identical by the auto-context spec) each predict their
    four-class probabilities over the whole frame; the fixed
    class-balanced logistic meta-model (FLACA_MODELS_DIR/
    condition-autocontext-v1, trained on out-of-fold probabilities
    whose context was computed inside each train strip's own crop)
    reads the EIGHT centre channels plus the Gaussian means of every
    channel at fixed sigma 8 and 24 (24 channels, flaca.
    condition_autocontext), blurred over the full frame with the same
    reflect101 Gaussian the training used on the strip crops; the
    result is cleaned with the SAME frozen persistence scale as the
    default learned condition (topology.TAU_CONDITION). The colour
    layer is untouched: the adopted condition's intact paint is where
    the palette (including the composed --context-colour) applies.

    model: a loaded (meta classifier, spec) pair from
    condition_autocontext.autocontext_load(); loaded here when None.
    cond_model / dino_model: the loaded base models, reused from the
    report's own loads when given (review E-11-1 F2: load once).
    feats: a shared (h, w, 43) feature stack, computed in a temp
    memmap when None and reused by the colour layer.

    Returns (labels uint8 grid, proba (h, w, 4) float32, classes,
    spec), or None when the auto-context model is absent/stale, a
    pinned base model is absent or stale, a base model's classes are
    not 1-4 in order, or the 16 tiled DINO channels cannot be
    computed (no torch/weights, photo shorter than one 518 px tile):
    the caller then uses the next condition layer, keeping the
    unflagged report byte-identical.
    """
    if model is None:
        model = condition_autocontext.autocontext_load()
    if model is None:
        return None
    meta, aspec = model
    if cond_model is None:
        cond_model = pixel_model.load()
    if dino_model is None:
        dino_model = pixel_dino.dino_load()
    if cond_model is None or dino_model is None:
        return None
    clf_p, _ = cond_model
    clf_d, dspec = dino_model
    if feats is None:
        with tempfile.TemporaryDirectory(prefix="flaca_pixel_") as td:
            feat_path = os.path.join(td, "features.mmap")
            pixel_features.write_features_mmap(rgb, feat_path)
            feats = pixel_features.read_features(feat_path, rgb.shape[:2])
    h, w = rgb.shape[:2]
    if h < pixel_dino.TILE or w < pixel_dino.TILE:
        return None
    if (list(np.asarray(clf_p.classes_).tolist()) != list(condition_autocontext.META_CLASSES)
            or list(np.asarray(clf_d.classes_).tolist()) != list(condition_autocontext.META_CLASSES)):
        return None
    p1 = pixel_model.predict_proba_rows(clf_p, feats, list(condition_autocontext.META_CLASSES))
    d = dspec["dino"]
    pca_mean = np.asarray(d["pca_mean"], np.float64)
    pca_comp = np.asarray(d["pca_components"], np.float64)
    with tempfile.TemporaryDirectory(prefix="flaca_dino_") as td:
        dino_path = os.path.join(td, "dino.mmap")
        if pixel_dino.compute_dino_channels(rgb, pca_mean, pca_comp, dino_path) is None:
            return None
        dino_stack = pixel_dino.read_dino(dino_path, (h, w))
        p2 = pixel_dino.predict_proba_rows(clf_d, feats, dino_stack,
                                           list(condition_autocontext.META_CLASSES))
    proba = condition_autocontext.predict_proba_rows(meta, p1, p2)
    classes = [int(c) for c in condition_autocontext.META_CLASSES]
    labels = topology.clean_layer(proba, classes, topology.TAU_CONDITION).astype(np.uint8)
    return labels, proba, classes, aspec


def learned_condition_render(rgb, cond_lab, dh, dw):
    """The 03_condition.png tint and the per-class frame shares of a
    learned (or persistence-cleaned) condition grid: the contract's four
    colours over the photo at 45/55, the shares as % of the frame."""
    tint = rgb.astype(np.float32).copy()
    for c in pixel_model.CONDITION_CLASSES:
        m = cond_lab == c
        if m.any():
            tint[m] = 0.45 * rgb[m] + 0.55 * np.array(pixel_model.CONTRACT_COLORS[c], np.float32)
    total = dh * dw
    shares = {pixel_model.CONTRACT_NAMES[c]: round(float((cond_lab == c).sum()) / total * 100.0, 2)
              for c in pixel_model.CONDITION_CLASSES}
    return tint.astype(np.uint8), shares


def learned_colour_labels(clf, feats, intact, rgb, slic_size):
    """The colour layer's grid (item E-10): palette ids 1..5 on the
    adopted condition result's intact (1) pixels, 0 on loss, stains and
    not-mural, with the spec's SLIC majority vote counting painted
    pixels only (it never merges across non-intact pixels).
    Returns an (h, w) uint8 grid."""
    lab = pixel_model.predict_colour(clf, feats, np.asarray(intact, bool))
    if slic_size:
        lab = pixel_model.slic_cleanup(lab, rgb, int(slic_size))
    return lab.astype(np.uint8)


def tomato_colour_sentence(cm, scene_model):
    """The report.pdf paragraph for the ToMATo palette (item E-16),
    with the frozen fit settings taken from flaca.tomato_colour's
    constants - not literals, so the PDF cannot drift from the code
    that produced the labels (review E-16-1 F2)."""
    return (f"Color classes are the palette DISCOVERED by ToMATo "
            f"(flaca.tomato_colour, item E-16): {cm['n_modes']} density "
            f"modes of the intact paint's shadow-corrected CIELab in the "
            f"two train strips, fitted with the frozen logDTM/kNN "
            f"settings (k={tomato_colour.K}, k_DTM={tomato_colour.K_DTM}, "
            f"dim {tomato_colour.DIM}, q {tomato_colour.Q}; seed "
            f"{tomato_colour.SEED}, at most {tomato_colour.MAX_SAMPLE:,} "
            f"pixels). The number of colours is the merge "
            f"threshold {cm['merge_threshold']:.3f} - the midpoint of "
            f"the largest gap in the fitted diagram's finite "
            f"prominences - not a chosen k and never a holdout result. "
            f"Every pixel of the frame is assigned to the nearest "
            f"surviving mode in the same scaled space, and the "
            f"unchanged persistence cleanup (tau "
            f"{cm['cleanup_tau']:g}) prunes the one-hot mode scores; "
            f"not paint (0) is applied only where the adopted "
            f"condition map is not intact. 02_colors.png and labels/"
            f"colour.png use this one consistent palette; the "
            f"percentages are of the frame. The scene step "
            f"(flaca.scene, {scene_model}) still provides the wall mask "
            f"and the painted shapes.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--learned-condition", action="store_true",
                    help="explicitly select the legacy learned pixel "
                         "condition model (FLACA_MODELS_DIR/pixel-v1) "
                         "plus the frozen persistence cleanup (item "
                         "E-13) instead of the default tiled-DINOv2 "
                         "model (item E-25). Use "
                         "--engine-condition to force the "
                         "flaca.condition engine.")
    ap.add_argument("--learned-colour", action="store_true",
                    help="explicitly select the legacy learned pixel "
                         "colour model (FLACA_MODELS_DIR/ "
                         "pixel-colour-v1) instead of the default "
                         "multiscale-context palette (item E-25). Use "
                         "--engine-colour to force the scene-aware "
                         "engine classes.")
    ap.add_argument("--engine-condition", action="store_true",
                    help="ablation switch (item E-11): force the "
                         "flaca.condition engine for 03 and "
                         "labels/condition.png even when the learned "
                         "condition model files are present")
    ap.add_argument("--engine-colour", action="store_true",
                    help="ablation switch (item E-11): force the "
                         "scene-aware colour classes for 02 and "
                         "labels/colour.png even when the learned "
                         "colour model files are present")
    ap.add_argument("--tomato-colour", action="store_true",
                    help="opt-in (item E-16): the ToMATo-discovered "
                         "palette (FLACA_MODELS_DIR/ "
                         "tomato-colour-v1) on the adopted "
                         "condition's intact paint; without the "
                         "model files this falls back to the "
                         "default colour layer")
    ap.add_argument("--dino-condition", action="store_true",
                    help="accepted for compatibility: the tiled-DINOv2 "
                         "condition model (FLACA_MODELS_DIR/ "
                         "pixel-dino-v1, 43 pixel features + 16 "
                         "streamed PCA channels) with the same frozen "
                         "persistence cleanup as the legacy learned "
                         "condition is already the default when its "
                         "files are present (item E-25). Use "
                         "--learned-condition for the legacy pixel-v1 "
                         "model, --engine-condition for the engine. "
                         "Without the model files, or when the 16 "
                         "channels cannot be computed (no "
                         "torch/weights, or the photo is shorter than "
                         "one 518 px tile), this falls back to the "
                         "previous default condition layer")
    ap.add_argument("--fusion-condition", action="store_true",
                    help="opt-in (item E-20): the stacked-"
                         "generalization fusion of the two condition "
                         "models (FLACA_MODELS_DIR/condition-fusion-"
                         "v1): one fixed class-balanced logistic "
                         "meta-classifier (seed 42, C=1) over the "
                         "eight out-of-fold probability channels of "
                         "pixel-v1 and pixel-dino-v1, predicted here "
                         "from the existing all-TRAIN base models "
                         "(pinned byte-identical by the fusion "
                         "spec), with the same frozen persistence "
                         "cleanup as the legacy learned condition "
                         "and the unchanged default colour layer. "
                         "Without the fusion model, a pinned base "
                         "model that is absent/stale, or when the 16 "
                         "tiled DINO channels cannot be computed, "
                         "this falls back to the default condition "
                         "layer (pixel-dino-v1 when it can run, "
                         "item E-25)")
    ap.add_argument("--autocontext-condition", action="store_true",
                    help="opt-in (item E-22): the learned spatial "
                         "auto-context condition model (FLACA_"
                         "MODELS_DIR/condition-autocontext-v1): the "
                         "same fixed class-balanced logistic "
                         "meta-classifier (seed 42, C=1) as the E-20 "
                         "fusion, reading the eight out-of-fold "
                         "probability channels of pixel-v1 and "
                         "pixel-dino-v1 plus the Gaussian means of "
                         "every channel at fixed sigma 8 and 24 "
                         "(24 channels; training context computed "
                         "inside each train strip's own crop, "
                         "inference over the full frame with the "
                         "same reflect101 Gaussian), predicted from "
                         "the existing all-TRAIN base models (pinned "
                         "byte-identical by the auto-context spec), "
                         "with the same frozen persistence cleanup "
                         "as the legacy learned condition. Takes "
                         "precedence over --fusion-condition when "
                         "both are given. Without the auto-context "
                         "model, a pinned base model that is "
                         "absent/stale, or when the 16 tiled DINO "
                         "channels cannot be computed, this falls "
                         "back to the next condition layer in the "
                         "chain (fusion, then the default "
                         "pixel-dino-v1, item E-25)")
    ap.add_argument("--stain-fusion-condition", action="store_true",
                    help="opt-in experiment (item E-26): the "
                         "stain-gated fusion. The existing pinned "
                         "models are each inferred once - the "
                         "tiled-DINOv2 base (FLACA_MODELS_DIR/"
                         "pixel-dino-v1) four-class probabilities "
                         "and the E-20 fused probabilities "
                         "(FLACA_MODELS_DIR/condition-fusion-v1 "
                         "meta over the pixel-v1 + pixel-dino-v1 "
                         "channels, bases pinned byte-identical) - "
                         "and ONLY the DINO grid's stain/deposit "
                         "channel is replaced by the fused "
                         "stain/deposit channel, with every row "
                         "renormalized so DINO's relative intact / "
                         "loss / not-mural probabilities are "
                         "preserved (flaca."
                         "condition_fusion.stain_fuse). The result "
                         "is cleaned with the same frozen "
                         "persistence cleanup as the default "
                         "learned condition; the colour layer is "
                         "the unchanged default palette on the "
                         "adopted condition. Takes precedence "
                         "over --autocontext-condition, "
                         "--fusion-condition and the default "
                         "condition layer. Without the fusion "
                         "model, a pinned base model that is "
                         "absent/stale, or when the 16 tiled DINO "
                         "channels cannot be computed, this falls "
                         "back to the next condition layer in the "
                         "chain (auto-context, fusion, then the "
                         "default pixel-dino-v1, item E-25)")
    ap.add_argument("--context-colour", action="store_true",
                    help="accepted for compatibility: the "
                         "multiscale-context colour model "
                         "(FLACA_MODELS_DIR/ "
                         "pixel-colour-context-v1, the 43 pixel "
                         "features + 6 neighbourhood colour means) on "
                         "the adopted condition's intact paint, with "
                         "the same frozen tau-2 colour cleanup, is "
                         "already the default when its files are "
                         "present (item E-25). Use --learned-colour "
                         "for the legacy pixel-colour-v1 palette, "
                         "--engine-colour for the scene-aware "
                         "classes. The condition layer is unchanged, "
                         "so labels/condition.png is byte-identical "
                         "to the default report. Without the model "
                         "files, or when they are stale, this falls "
                         "back to the previous default colour layer")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    metrics = {"engine": "2026-12-11 (scene-aware color classes, paint-loss condition map, painted shapes)",
               "image": Path(args.image).name}

    pic = load_picture(args.image)
    W, H = pic.size
    dw, dh = display_size(W, H)
    rgb = resize_rgb(pic.rgb, (dw, dh), pic.alpha)
    Image.fromarray(rgb).save(out / "01_original.jpg", quality=88)

    # scene step (flaca.scene): the wall mask, per-region classes and the
    # painted bands. 02_colors.png is rendered after the label step: the
    # learned palette (the context model by default, item E-25, else the
    # legacy pixel-colour-v1) replaces the scene's per-region classes
    t0 = time.perf_counter()
    res = scene.scene_map(rgb)
    metrics["colors"] = [{"label": c.label, "name": c.name, "hex": c.hex, "munsell": c.munsell,
                          "percent": round(c.percent, 2), "excluded": c.excluded,
                          "band": c.band or None} for c in res.classes]
    metrics["colors_seconds"] = round(time.perf_counter() - t0, 2)
    metrics["scene"] = {"model": res.model, "size": res.token_size, "k": res.k, "regions": res.regions}
    metrics["shadow_corrected"] = True
    metrics["wall_share_pct"] = round(res.wall_share_pct, 2)

    # 02_scene: the scene regions, labelled; the stucco-lost strips are excluded
    cmap = np.zeros((dh, dw, 3), np.uint8)
    tab = plt.get_cmap("tab20")
    j = 0
    legend = []
    label_pts = []
    for r in res.regions:  # already ordered top to bottom
        color = (128, 128, 128) if r["excluded"] else tuple(int(v * 255) for v in tab(j % 20)[:3])
        if not r["excluded"]:
            j += 1
        cmap[res.labels == r["id"]] = color
        label = r["name"] + (" (excl.)" if r["excluded"] else "")
        legend.append((f"{label} {r['percent']:.1f} %", color))
        ys, xs = np.where(res.labels == r["id"])
        if len(ys):
            label_pts.append((label, int(xs.mean()), int(ys.mean()), color))
    # the PIL image is made AFTER the map is fully filled:
    # Image.fromarray copies the buffer
    cmap_img = Image.fromarray(cmap)
    draw = ImageDraw.Draw(cmap_img)
    for label, cx, cy, color in label_pts:
        bright = sum(color) / 3 > 140
        draw.text((cx - draw.textlength(label) / 2, cy - 6), label,
                  fill=(10, 10, 10) if bright else (245, 245, 245))
    save_map(out / "02_scene.png", np.asarray(cmap_img), legend,
             f"Scene regions ({res.model}, k={res.k}); excluded regions are not counted in the paint percentages")

    # 03 condition + labels: the condition layer by default (item E-25,
    # promoting the scored E-19 combination to the no-flags report) is
    # the tiled-DINOv2 model (FLACA_MODELS_DIR/pixel-dino-v1, item
    # E-17) when its files are present and its 16 channels can be
    # computed, with the full-frame probabilities cleaned at the frozen
    # persistence scales (flaca.topology, item E-13); --learned-
    # condition forces the legacy learned pixel model (FLACA_MODELS_DIR/
    # pixel-v1, items E-9/E-11/E-13), --engine-condition the
    # paint-loss-per-band engine (flaca.condition), reusing the scene
    # step. Any absent, stale or unreadable model or feature spec, or a
    # photo too small to tile, falls back to the next layer down to
    # the engine. The colour layer is promoted the same way (item
    # E-25): the multiscale-context palette (FLACA_MODELS_DIR/
    # pixel-colour-context-v1, item E-18) by default, --learned-colour
    # the legacy pixel-colour-v1 (items E-10/E-11/E-13), --engine-
    # colour the scene classes; each learned colour layer cleans its
    # full-frame UNZEROED probabilities and applies colour 0 only
    # after the cleaned condition mask is final (item E-13). The
    # 43-feature stack is computed once and shared.
    t0 = time.perf_counter()
    cond_res = None
    cond_lab, lspec = None, None
    cond_proba = None
    cond_classes = None
    cond_is_dino = False
    cond_is_fusion = False
    cond_is_autocontext = False
    cond_is_stain = False
    cond_part = "engine"
    topo_components = None
    # each layer decides independently from its own model files:
    # present, compatible and loadable -> learned + cleanup; absent,
    # stale or corrupt -> the next layer down to the engine (or the
    # --engine-* switch). Each model is loaded at most once here and
    # reused below (review E-11-1 F2). The default condition layer
    # (item E-25) is the tiled-DINOv2 59-feature model: --learned-
    # condition opts out of it for the legacy pixel-v1 model, and if
    # its 16 channels cannot be computed it falls back to the next
    # layer, so every report runs to completion.
    cond_loaded = None if args.engine_condition else pixel_model.load()
    dino_loaded = None
    if not args.engine_condition and not args.learned_condition:
        dino_loaded = pixel_dino.dino_load()
        if dino_loaded is None:
            print(f"condition: FLACA_MODELS_DIR/{pixel_dino.DINO_VERSION} "
                  "is absent or stale - using the previous default "
                  "condition layer (pixel-v1 when present, else the "
                  "engine)", file=sys.stderr)
    fusion_loaded = None
    if args.fusion_condition and not args.engine_condition:
        fusion_loaded = condition_fusion.fusion_load()
        if fusion_loaded is None:
            print(f"fusion-condition: FLACA_MODELS_DIR/"
                  f"{condition_fusion.FUSION_VERSION} is absent or stale "
                  "(or a pinned base model changed) - using the default "
                  "condition layer", file=sys.stderr)
    autocontext_loaded = None
    if args.autocontext_condition and not args.engine_condition:
        autocontext_loaded = condition_autocontext.autocontext_load()
        if autocontext_loaded is None:
            print(f"autocontext-condition: FLACA_MODELS_DIR/"
                  f"{condition_autocontext.AUTOCONTEXT_VERSION} is absent or "
                  "stale (or a pinned base model changed) - using the next "
                  "condition layer", file=sys.stderr)
    stain_loaded = None
    if args.stain_fusion_condition and not args.engine_condition:
        stain_loaded = condition_fusion.fusion_load()
        if stain_loaded is None:
            print(f"stain-fusion-condition: FLACA_MODELS_DIR/"
                  f"{condition_fusion.FUSION_VERSION} is absent or stale "
                  "(or a pinned base model changed) - using the next "
                  "condition layer", file=sys.stderr)
    colour_cmf = None if args.engine_colour else pixel_model.colour_load()
    context_loaded = None
    if not args.engine_colour and not args.learned_colour:
        context_loaded = colour_context.context_load()
        if context_loaded is None:
            print(f"colour: FLACA_MODELS_DIR/{colour_context.CONTEXT_MODEL_VERSION} "
                  "is absent or stale - using the previous default "
                  "colour layer (pixel-colour-v1 when present, else "
                  "the engine)", file=sys.stderr)
    feats = None
    td = None
    if (cond_loaded is not None or dino_loaded is not None or colour_cmf is not None
            or context_loaded is not None):
        td = tempfile.TemporaryDirectory(prefix="flaca_pixel_")
        feat_path = os.path.join(td.name, "features.mmap")
        pixel_features.write_features_mmap(rgb, feat_path)
        feats = pixel_features.read_features(feat_path, rgb.shape[:2])
    try:
        dino_res = None
        fusion_res = None
        autocontext_res = None
        stain_res = None
        # The opt-in --stain-fusion-condition (item E-26) takes
        # precedence over --autocontext-condition (item E-22), which
        # takes precedence over --fusion-condition (item E-20), which
        # takes precedence over the default condition layer - the
        # tiled-DINOv2 model (item E-25) when not opted out with
        # --learned-condition - and over the legacy pixel-v1 model:
        # the first three combine the two base models themselves (the
        # stain-gated path computes each base's probabilities once
        # and replaces only DINO's stain channel with the fused one).
        # On any failure (a pinned base model absent/stale, the 16
        # channels uncomputable, the model absent) the chain falls
        # through to the next layer, so the report always runs to
        # completion.
        if stain_loaded is not None:
            stain_res = stain_fusion_condition_labels(
                rgb, model=stain_loaded,
                feats=feats, cond_model=cond_loaded, dino_model=dino_loaded)
            if stain_res is None:
                print("stain-fusion-condition: a pinned base model is "
                      "absent or stale, or the 16 tiled channels could "
                      "not be computed - using the next condition layer",
                      file=sys.stderr)
        if stain_res is None and autocontext_loaded is not None:
            autocontext_res = autocontext_condition_labels(
                rgb, model=autocontext_loaded,
                feats=feats, cond_model=cond_loaded, dino_model=dino_loaded)
            if autocontext_res is None:
                print("autocontext-condition: a pinned base model is "
                      "absent or stale, or the 16 tiled channels could "
                      "not be computed - using the next condition layer",
                      file=sys.stderr)
        if stain_res is None and autocontext_res is None and fusion_loaded is not None:
            fusion_res = fusion_condition_labels(rgb, model=fusion_loaded,
                                                 feats=feats,
                                                 cond_model=cond_loaded,
                                                 dino_model=dino_loaded)
            if fusion_res is None:
                print("fusion-condition: a pinned base model is absent "
                      "or stale, or the 16 tiled channels could not be "
                      "computed - using the default condition layer",
                      file=sys.stderr)
        if (stain_res is None and autocontext_res is None and fusion_res is None
                and dino_loaded is not None):
            dino_res = dino_condition_labels(rgb, model=dino_loaded, feats=feats)
            if dino_res is None:
                print("condition: the 16 tiled DINOv2 channels could not "
                      "be computed (torch/weights missing, or the "
                      "photo is shorter than one 518 px tile) - using "
                      "the previous default condition layer (pixel-v1 "
                      "when present, else the engine)", file=sys.stderr)
        if stain_res is not None:
            cond_lab, cond_proba, cond_classes, lspec = stain_res
            cond_is_stain = True
            cond_part = (f"stain-fusion (DINO probabilities with the fused "
                         f"stain/deposit channel, condition-fusion-v1) + "
                         f"cleanup tau {topology.TAU_CONDITION:g}")
        elif autocontext_res is not None:
            cond_lab, cond_proba, cond_classes, lspec = autocontext_res
            cond_is_autocontext = True
            cond_part = (f"condition-autocontext-v1 (meta logreg over the "
                         f"{condition_autocontext.N_CHANNELS} auto-context "
                         f"channels of pixel-v1 + pixel-dino-v1 "
                         f"probabilities) + cleanup tau {topology.TAU_CONDITION:g}")
        elif fusion_res is not None:
            cond_lab, cond_proba, cond_classes, lspec = fusion_res
            cond_is_fusion = True
            cond_part = (f"condition-fusion-v1 (meta logreg over pixel-v1 + "
                         f"pixel-dino-v1 probabilities) + cleanup tau "
                         f"{topology.TAU_CONDITION:g}")
        elif dino_res is not None:
            cond_lab, cond_proba, cond_classes, lspec = dino_res
            cond_is_dino = True
            cond_part = (f"pixel-dino-v1 ({lspec['algorithm']}, SLIC {lspec['slic_size']}, "
                         f"+16 tiled DINOv2 channels) + cleanup tau {topology.TAU_CONDITION:g}")
        elif cond_loaded is not None:
            clf_c, lspec = cond_loaded
            cond_lab, cond_proba, cond_classes = cleaned_condition_labels(clf_c, feats)
            cond_part = (f"pixel-v1 ({lspec['algorithm']}, SLIC {lspec['slic_size']}) "
                         f"+ cleanup tau {topology.TAU_CONDITION:g}")
        if cond_lab is not None:
            cond_argmax = np.array(cond_classes, np.int32)[cond_proba.argmax(axis=-1)]
            topo_components = {"condition": [topology.per_class_components(cond_argmax),
                                              topology.per_class_components(cond_lab)]}
            tint, cond_shares = learned_condition_render(rgb, cond_lab, dh, dw)
            if cond_is_stain:
                cond_title = (f"Condition (stain-gated fusion: DINO class "
                              f"probabilities with the fused stain/deposit "
                              f"channel + persistence cleanup tau "
                              f"{topology.TAU_CONDITION:g}): % of the frame")
                cond_model = (f"stain-gated fusion (pixel-dino-v1 "
                              f"probabilities with the condition-fusion-v1 "
                              f"fused stain/deposit channel, bases pinned "
                              f"byte-identical) + persistence cleanup "
                              f"(tau {topology.TAU_CONDITION:g})")
            elif cond_is_autocontext:
                cond_title = (f"Condition (learned spatial auto-context, "
                              f"meta logreg seed {condition_autocontext.SEED}, C "
                              f"{condition_autocontext.META_C:g} over the "
                              f"{condition_autocontext.N_CHANNELS} probability "
                              f"channels + sigma-8/24 means, + persistence cleanup "
                              f"tau {topology.TAU_CONDITION:g}): % of the frame")
                cond_model = (f"learned auto-context {condition_autocontext.AUTOCONTEXT_VERSION} "
                              f"(class-balanced logreg meta over the "
                              f"{condition_autocontext.N_CHANNELS} channels: the "
                              f"{condition_autocontext.CENTRE_CHANNELS} probability "
                              f"centres of pixel-v1 + pixel-dino-v1 and their "
                              f"Gaussian means at sigma "
                              f"{'/'.join(str(int(s)) for s in condition_autocontext.SIGMAS)}) "
                              f"+ persistence cleanup "
                              f"(tau {topology.TAU_CONDITION:g})")
            elif cond_is_fusion:
                cond_title = (f"Condition (fused pixel + DINOv2 probabilities, "
                              f"meta logreg seed {condition_fusion.SEED}, C "
                              f"{condition_fusion.META_C:g} + persistence cleanup "
                              f"tau {topology.TAU_CONDITION:g}): % of the frame")
                cond_model = (f"stacked fusion {condition_fusion.FUSION_VERSION} "
                              f"(class-balanced logreg meta over the "
                              f"{condition_fusion.N_CHANNELS} probability "
                              f"channels of pixel-v1 + pixel-dino-v1) + "
                              f"persistence cleanup "
                              f"(tau {topology.TAU_CONDITION:g})")
            elif cond_is_dino:
                cond_title = (f"Condition (tiled DINOv2 pixel model, {lspec['algorithm']}, "
                              f"SLIC {lspec['slic_size']} + persistence cleanup tau "
                              f"{topology.TAU_CONDITION:g}): % of the frame")
                cond_model = (f"tiled DINOv2 pixel model {lspec['algorithm']}/SLIC "
                              f"{lspec['slic_size']} (59 features) + persistence cleanup "
                              f"(tau {topology.TAU_CONDITION:g})")
            else:
                cond_title = (f"Condition (learned pixel model, {lspec['algorithm']}, "
                              f"SLIC {lspec['slic_size']} "
                              f"+ persistence cleanup tau {topology.TAU_CONDITION:g}): % of the frame")
                cond_model = (f"pixel model {lspec['algorithm']}/SLIC {lspec['slic_size']} "
                              f"+ persistence cleanup (tau {topology.TAU_CONDITION:g})")
            save_map(out / "03_condition.png", tint,
                     [(f"{pixel_model.CONTRACT_NAMES[c]} {cond_shares[pixel_model.CONTRACT_NAMES[c]]:.1f} %",
                       pixel_model.CONTRACT_COLORS[c]) for c in pixel_model.CONDITION_CLASSES],
                     cond_title)
            metrics["condition"] = {"model": cond_model, "percent": cond_shares}
            metrics["condition_regions"] = []
        else:
            cond_res = condition_map(rgb, res)
            tint = rgb.astype(np.float32).copy()
            for c in CONDITION_CLASS_ORDER:
                m = cond_res.labels == c
                if m.any():
                    tint[m] = 0.45 * rgb[m] + 0.55 * np.array(condition.CLASS_COLORS[c], np.float32)
            mapped = max(1, cond_res.mapped_px)
            cond_shares = {condition.CLASS_NAMES[c]: round(float((cond_res.labels == c).sum()) / mapped * 100.0, 2)
                           for c in CONDITION_CLASS_ORDER}
            save_map(out / "03_condition.png", tint.astype(np.uint8),
                     [(f"{condition.CLASS_NAMES[c]} {cond_shares[condition.CLASS_NAMES[c]]:.1f} %",
                       condition.CLASS_COLORS[c]) for c in CONDITION_CLASS_ORDER],
                     f"Condition ({cond_res.model}): paint loss per band, % of the mapped wall surface")
            metrics["condition"] = {"model": cond_res.model, "percent": cond_shares}
            metrics["condition_regions"] = [
                {"region": r.name, "percent_of_wall": r.percent_of_wall,
                 "intact_pct": r.shares["intact_pct"], "loss_pct": r.shares["loss_pct"],
                 "dark_pct": r.shares["dark_pct"], "white_pct": r.shares["white_pct"]}
                for r in cond_res.regions]
        metrics["condition_seconds"] = round(time.perf_counter() - t0, 2)

        # labels: the scorer's contract maps (labels/condition.png,
        # labels/colour.png). condition.png is the cleaned learned grid
        # when the condition model ran (the same grid as 03), else the
        # engine's mapping. colour.png: with both models present, the
        # cleaned unzeroed learned palette, 0 off the cleaned
        # condition's intact paint (item E-13); with only the colour
        # model, the learned palette on the adopted condition's intact
        # pixels (item E-10); else one id per scene class on the intact
        # pixels
        t0 = time.perf_counter()
        adopted = cond_lab if cond_lab is not None else contract_condition_grid(res, cond_res)
        if cond_lab is None:
            cond_lab = adopted
        colour_model_str = None
        tomato_palette = None
        tomato_loaded = None
        if args.tomato_colour:
            # the ToMATo-discovered palette (item E-16): nearest
            # surviving mode in the frozen scaled CIELab space, the
            # one-hot mode scores cleaned at the unchanged tau 2, and
            # colour 0 only off the final intact mask. The condition
            # layer is untouched, so labels/condition.png is
            # byte-identical to the no-flags default.
            tomato_loaded = tomato_colour.tomato_load()
            if tomato_loaded is None:
                print(f"tomato-colour: FLACA_MODELS_DIR/{tomato_colour.TOMATO_VERSION} "
                      "is absent or stale - using the default colour layer",
                      file=sys.stderr)
        if tomato_loaded is not None:
            model_t, tspec = tomato_loaded
            k = int(tspec["n_modes"])
            lp, a, b = tomato_colour.shadow_cielab_grids(rgb)
            assign = tomato_colour.assign_nearest_full(lp, a, b, model_t)
            one = tomato_colour.mode_one_hot(assign, k)
            tomato_full = topology.clean_layer(one, list(range(1, k + 1)),
                                               topology.TAU_COLOUR,
                                               unknown="argmax").astype(np.uint8)
            colour_lab = np.where(cond_lab == 1, tomato_full, 0).astype(np.uint8)
            # each mode's swatch is the mean ABSOLUTE CIELab of the
            # pixels it owns: the fitted L' is a shadow residual, and
            # rendered as an absolute lightness it clips to near-black
            # (review E-16-1 F1)
            display = tomato_colour.mode_display_lab(
                colour_lab, tomato_colour.absolute_cielab(rgb), model_t, k)
            tomato_palette = [(i + 1, f"mode {i + 1}",
                               tomato_colour.cielab_to_rgb(display[i]))
                              for i in range(k)]
            colour_model_str = (f"tomato-colour-v1 ({k} modes, merge threshold "
                                f"{float(tspec['merge_threshold']):.3f}) + cleanup tau "
                                f"{topology.TAU_COLOUR:g}")
            metrics["colour_model"] = {
                "method": "tomato", "n_modes": k,
                "merge_threshold": float(tspec["merge_threshold"]),
                "cleanup_tau": topology.TAU_COLOUR,
                "modes": [{"id": cid, "name": name,
                           "hex": "#%02x%02x%02x" % rgb_c}
                          for cid, name, rgb_c in tomato_palette],
            }
            if topo_components is not None:
                topo_components["colour"] = [topology.per_class_components(assign),
                                             topology.per_class_components(tomato_full)]
        elif context_loaded is not None and cond_proba is not None:
            # the default colour layer (item E-25, promoted from the
            # E-18 opt-in): the 49-feature multiscale-context palette
            # (the unchanged 43 flaca.pixel_features + 6 neighbourhood
            # colour means, flaca.colour_context), cleaned at the
            # unchanged frozen tau, colour 0 only off the cleaned
            # condition's intact paint. The condition layer is
            # untouched, so labels/condition.png is byte-identical to
            # the report with the same condition layer and
            # --learned-colour.
            clf_x, xspec = context_loaded
            h_x, w_x = rgb.shape[:2]
            with tempfile.TemporaryDirectory(prefix="flaca_ctx_") as ctxd:
                ctx_path = os.path.join(ctxd, "context.mmap")
                colour_context.write_context_mmap(rgb, ctx_path)
                ctx_stack = colour_context.read_context(ctx_path, (h_x, w_x))
            colour_proba = colour_context.predict_proba_rows(
                clf_x, feats, ctx_stack, clf_x.classes_)
            colour_full = topology.clean_layer(colour_proba,
                                               [int(c) for c in clf_x.classes_],
                                               topology.TAU_COLOUR,
                                               unknown="argmax").astype(np.uint8)
            colour_lab = np.where(cond_lab == 1, colour_full, 0).astype(np.uint8)
            col_argmax = np.array([int(c) for c in clf_x.classes_], np.int32)[
                colour_proba.argmax(axis=-1)]
            topo_components["colour"] = [topology.per_class_components(col_argmax),
                                         topology.per_class_components(colour_full)]
            colour_model_str = (f"pixel-colour-context-v1 ({xspec['algorithm']}, "
                                f"+6 neighbourhood means) + cleanup tau "
                                f"{topology.TAU_COLOUR:g}")
            metrics["colour_model"] = {"algorithm": xspec["algorithm"],
                                       "slic_size": int(xspec.get("slic_size", 0)),
                                       "cleanup_tau": topology.TAU_COLOUR,
                                       "n_features": colour_context.N_FEATURES,
                                       "context_version": xspec["context_version"]}
        elif cond_proba is not None and colour_cmf is not None:
            # both models present: item E-13's contract. The colour
            # layer cleans its UNZEROED full-frame probabilities, so a
            # filled condition hole (a newly intact pixel) carries the
            # model's own colour; the raw-argmax fallback keeps a
            # palette id where no cleaned class survives (review
            # E-12-1 F1: intact paint may never come out 0). The
            # not-paint mask is applied only now, after the cleaned
            # condition mask is final.
            clf_k, cspec = colour_cmf
            colour_proba = pixel_model.predict_proba_rows(clf_k, feats, clf_k.classes_)
            colour_full = topology.clean_layer(colour_proba,
                                               [int(c) for c in clf_k.classes_],
                                               topology.TAU_COLOUR,
                                               unknown="argmax").astype(np.uint8)
            colour_lab = np.where(cond_lab == 1, colour_full, 0).astype(np.uint8)
            col_argmax = np.array([int(c) for c in clf_k.classes_], np.int32)[
                colour_proba.argmax(axis=-1)]
            topo_components["colour"] = [topology.per_class_components(col_argmax),
                                         topology.per_class_components(colour_full)]
            colour_model_str = (f"pixel-colour-v1 ({cspec['algorithm']}, SLIC {cspec['slic_size']}) "
                                f"+ cleanup tau {topology.TAU_COLOUR:g}")
            metrics["colour_model"] = {"algorithm": cspec["algorithm"],
                                       "slic_size": int(cspec.get("slic_size", 0)),
                                       "cleanup_tau": topology.TAU_COLOUR}
        elif colour_cmf is not None and feats is not None:
            clf_k, cspec = colour_cmf
            colour_lab = learned_colour_labels(clf_k, feats, adopted == 1, rgb,
                                               int(cspec.get("slic_size", 0)))
            colour_model_str = f"pixel-colour-v1 ({cspec['algorithm']}, SLIC {cspec['slic_size']})"
            metrics["colour_model"] = {"algorithm": cspec["algorithm"],
                                       "slic_size": int(cspec.get("slic_size", 0))}
        else:
            colour_lab = contract_colour_grid(res, adopted == 1)
        if topo_components is not None:
            metrics["topology"] = {"tau_condition": topology.TAU_CONDITION,
                                   "components": topo_components}
            if "colour" in topo_components:
                metrics["topology"]["tau_colour"] = topology.TAU_COLOUR
        label_shares = _label_shares(cond_lab, colour_lab)
        parts = [cond_part]
        if colour_model_str:
            parts.append(colour_model_str)
        metrics["labels_model"] = " + ".join(parts)
        labels_dir = out / "labels"
        labels_dir.mkdir(exist_ok=True)
        Image.fromarray(cond_lab).save(labels_dir / "condition.png")
        Image.fromarray(colour_lab).save(labels_dir / "colour.png")
        metrics["labels"] = label_shares
        metrics["labels_seconds"] = round(time.perf_counter() - t0, 2)

        # 02 colors: the learned palette when switched on (02 and
        # labels/colour.png are this one consistent palette, item E-10),
        # else the scene-aware classes, each shown in its mean photo
        # colour, percentages of the painted wall
        t0 = time.perf_counter()
        if colour_model_str and tomato_palette is not None:
            # the discovered palette: each mode shown in its own
            # CIELab colour (item E-16)
            total = dh * dw
            cmap = np.full((dh, dw, 3), pixel_model.COLOUR_NOT_PAINT_RGB, np.uint8)
            for cid, name, rgb_c in tomato_palette:
                cmap[colour_lab == cid] = rgb_c
            legend = [(f"{name} {100.0 * float((colour_lab == cid).sum()) / total:.1f} %",
                       rgb_c) for cid, name, rgb_c in tomato_palette]
            legend.append((f"not paint {100.0 * float((colour_lab == 0).sum()) / total:.1f} %",
                           pixel_model.COLOUR_NOT_PAINT_RGB))
            save_map(out / "02_colors.png", cmap, legend,
                     "Colour palette (ToMATo density modes on intact paint): % of the frame")
            metrics["colors_learned"] = [
                {"id": 0, "name": "not paint",
                 "hex": "#%02x%02x%02x" % pixel_model.COLOUR_NOT_PAINT_RGB,
                 "percent": round(100.0 * float((colour_lab == 0).sum()) / total, 2)}] + [
                {"id": cid, "name": name,
                 "hex": "#%02x%02x%02x" % rgb_c,
                 "percent": round(100.0 * float((colour_lab == cid).sum()) / total, 2)}
                for cid, name, rgb_c in tomato_palette]
        elif colour_model_str:
            total = dh * dw
            cmap = np.full((dh, dw, 3), pixel_model.COLOUR_NOT_PAINT_RGB, np.uint8)
            for c in pixel_model.COLOUR_CLASSES:
                cmap[colour_lab == c] = pixel_model.COLOUR_RGB[c]
            legend = [(f"{pixel_model.COLOUR_NAMES[c]} {100.0 * float((colour_lab == c).sum()) / total:.1f} %",
                       pixel_model.COLOUR_RGB[c]) for c in pixel_model.COLOUR_CLASSES]
            legend.append((f"not paint {100.0 * float((colour_lab == 0).sum()) / total:.1f} %",
                           pixel_model.COLOUR_NOT_PAINT_RGB))
            save_map(out / "02_colors.png", cmap, legend,
                     "Colour palette (learned model, intact paint only): % of the frame")
            metrics["colors_learned"] = [
                {"id": 0, "name": "not paint",
                 "hex": "#%02x%02x%02x" % pixel_model.COLOUR_NOT_PAINT_RGB,
                 "percent": round(100.0 * float((colour_lab == 0).sum()) / total, 2)}] + [
                {"id": c, "name": pixel_model.COLOUR_NAMES[c],
                 "hex": "#%02x%02x%02x" % tuple(pixel_model.COLOUR_RGB[c]),
                 "percent": round(100.0 * float((colour_lab == c).sum()) / total, 2)}
                for c in pixel_model.COLOUR_CLASSES]
        else:
            cmap = np.zeros((dh, dw, 3), np.uint8)
            for c in res.classes:
                cmap[res.class_labels == c.index] = c.rgb
            legend = [(f"{c.label} {c.name} {c.percent:.1f} %{' (excluded)' if c.excluded else ''}", c.rgb)
                      for c in res.classes]
            save_map(out / "02_colors.png", cmap, legend,
                     f"Color classes (scene-aware, {res.model}, k={res.k}), % of the wall, each in its mean color")
        metrics["colors02_seconds"] = round(time.perf_counter() - t0, 2)
    finally:
        if td is not None:
            td.cleanup()

    # 04 shapes: the painted shapes (bands, scallops, figures and the
    # stucco-lost edges), each a contour of a paint-family mask, so the
    # outlines follow the real painted boundaries (feedback of 2026-12-11)
    t0 = time.perf_counter()
    shapes = painted_shapes.painted_shapes(rgb, res)
    shp = painted_shapes.draw_shapes(rgb, shapes)
    n_by_type = {t: sum(1 for s in shapes if s.type == t) for t in painted_shapes.TYPE_ORDER}
    n_shapes = len(shapes)
    save_map(out / "04_shapes.png", shp,
             [(f"{t} {n_by_type[t]} outlines", painted_shapes.TYPE_COLORS[t])
              for t in painted_shapes.TYPE_ORDER if n_by_type[t]],
             f"Painted shapes ({n_shapes} outlines): the outlines follow the "
             f"paint-family boundaries, not the color-class regions")
    metrics["shapes"] = {"regions": n_shapes,
                         "by_type": {t: n_by_type[t] for t in painted_shapes.TYPE_ORDER},
                         "seconds": round(time.perf_counter() - t0, 2)}

    # 05 geometry: only an illumination estimate for now (large-scale lightness)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    L = lab[..., 0].astype(np.float32)
    shade = cv2.GaussianBlur(L, (0, 0), sigmaX=max(dw, dh) / 40)
    shade_rgb = plt.get_cmap("magma")((shade - shade.min()) / max(1e-6, np.ptp(shade)))[..., :3]
    save_map(out / "05_geometry.png", (shade_rgb * 255).astype(np.uint8),
             [(f"lightness range {shade.min() / 2.55:.0f}–{shade.max() / 2.55:.0f} L*", (230, 120, 60))],
             "Geometry: illumination estimate only (no wall plane, no projection correction yet)")
    metrics["illumination_L_range"] = [round(float(shade.min() / 2.55), 1), round(float(shade.max() / 2.55), 1)]

    metrics["seconds_total"] = round(time.perf_counter() - t_start, 2)
    metrics["peak_memory_mb"] = round(peak_mb(), 0)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # report.pdf
    from flaca.report import ReportPDF
    pdf = ReportPDF("FLACA daily report")
    pdf.add_page()
    pdf.heading(f"Daily report · {time.strftime('%Y-%m-%d')}")
    pdf.para(f"Photo: {metrics['image']} ({W} x {H} px). Engine: {metrics['engine']}. "
             f"Run time {metrics['seconds_total']} s, peak memory {metrics['peak_memory_mb']:.0f} MB.")
    if cond_is_stain:
        cond_sentence = (f"The condition map (03, labels/condition.png) is the "
                         f"stain-gated fusion experiment (flaca.condition_fusion."
                         f"stain_fuse, item E-26): the two existing pinned models "
                         f"are each inferred once - the tiled-DINOv2 base "
                         f"(flaca.pixel_dino, 43 + 16 tiled DINOv2 "
                         f"channels) and the E-20 stacked fusion "
                         f"(condition-fusion-v1: one fixed class-balanced "
                         f"logistic meta-classifier over the eight probability "
                         f"channels of pixel-v1 and pixel-dino-v1, both bases "
                         f"pinned byte-identical by sha256) - and ONLY the "
                         f"DINO grid's stain/deposit channel is replaced by "
                         f"the fused grid's stain/deposit channel, every row "
                         f"renormalized so DINO's relative intact / loss / "
                         f"not-mural probabilities are preserved. The fused "
                         f"stain channel is the residual the full E-20 fusion "
                         f"demonstrated (0.617 holdout IoU vs 0.473 for the "
                         f"DINO base alone); restricting it to one channel is "
                         f"the hypothesis under test. Its full-frame "
                         f"probabilities are cleaned with the same frozen "
                         f"persistence scale (flaca.topology, tau "
                         f"{topology.TAU_CONDITION:g}); without the fusion "
                         f"model, or when a pinned base model is no longer "
                         f"byte-identical or the 16 channels cannot be "
                         f"computed, the next condition layer takes over. "
                         f"Class 4 marks the stucco-lost zones (not mural).")
    elif cond_is_autocontext:
        cond_sentence = (f"The condition map (03, labels/condition.png) is the learned "
                         f"spatial auto-context of the two condition models (flaca."
                         f"condition_autocontext, item E-22): one fixed class-balanced "
                         f"logistic meta-classifier (seed {condition_autocontext.SEED}, C "
                         f"{condition_autocontext.META_C:g}) over the "
                         f"{condition_autocontext.N_CHANNELS} channels - the "
                         f"{condition_autocontext.CENTRE_CHANNELS} probability channels "
                         f"of pixel-v1 (43 features) and pixel-dino-v1 (43 + 16 tiled "
                         f"DINOv2 channels) plus the Gaussian means of every channel at "
                         f"fixed sigma 8 and 24 - predicted from the existing all-TRAIN "
                         f"base models, which the auto-context spec pins "
                         f"byte-identical by sha256. The meta-classifier was trained "
                         f"only on out-of-fold probabilities (each train strip scored by "
                         f"the opposite strip's model, with that fold's own train-only "
                         f"DINO PCA) whose spatial context was computed inside each "
                         f"strip's own crop, so no holdout pixel shaped it. Its "
                         f"full-frame probabilities are cleaned with the same frozen "
                         f"persistence scale (flaca.topology, tau {topology.TAU_CONDITION:g}); "
                         f"without the auto-context model, or when a pinned base model is "
                         f"no longer byte-identical or the 16 channels cannot be "
                         f"computed, the next condition layer takes over. Class 4 marks "
                         f"the stucco-lost zones (not mural).")
    elif cond_is_fusion:
        cond_sentence = (f"The condition map (03, labels/condition.png) is the stacked-"
                         f"generalization fusion of the two condition models (flaca."
                         f"condition_fusion, item E-20): one fixed class-balanced logistic "
                         f"meta-classifier (seed {condition_fusion.SEED}, C "
                         f"{condition_fusion.META_C:g}) over the "
                         f"{condition_fusion.N_CHANNELS} probability channels of pixel-v1 "
                         f"(43 features) and pixel-dino-v1 (43 + 16 tiled DINOv2 "
                         f"channels), predicted from the existing all-TRAIN base models, "
                         f"which the fusion spec pins byte-identical by sha256. The meta-"
                         f"classifier was trained only on out-of-fold probabilities (each "
                         f"train strip scored by the opposite strip's model, with that "
                         f"fold's own train-only DINO PCA), so no holdout pixel shaped it. "
                         f"Its full-frame probabilities are cleaned with the same frozen "
                         f"persistence scale (flaca.topology, tau {topology.TAU_CONDITION:g}); "
                         f"without the fusion model, or when a pinned base model is no longer "
                         f"byte-identical or the 16 channels cannot be computed, the default "
                         f"condition layer takes over. Class 4 marks the stucco-lost zones "
                         f"(not mural).")
    elif cond_is_dino:
        cond_sentence = (f"The condition map (03, labels/condition.png) is the tiled-DINOv2 "
                         f"pixel model (flaca.pixel_dino, {lspec['algorithm']}, SLIC majority vote "
                         f"at size {lspec['slic_size']}, item E-17): the unchanged 43 shadow-"
                         f"corrected CIELab, multi-scale filter and LBP texture features plus 16 "
                         f"channels of a frozen ViT-S/14 run on native 518x518 tiles (50 % "
                         f"overlap, edge-anchored), projected by a PCA fitted on the train "
                         f"strips' token centres only. Its full-frame probabilities are cleaned "
                         f"with the same frozen persistence scale (flaca.topology, tau "
                         f"{topology.TAU_CONDITION:g}); without the model files, or when the 16 "
                         f"channels cannot be computed, the default condition layer takes over. "
                         f"Class 4 marks the stucco-lost zones (not mural).")
    elif lspec:
        cond_sentence = (f"The condition map (03, labels/condition.png) is a learned per-pixel model "
                         f"(flaca.pixel_model, {lspec['algorithm']}, SLIC majority vote at size "
                         f"{lspec['slic_size']}): 43 shadow-corrected CIELab, multi-scale filter and "
                         f"LBP texture features per pixel, trained on the two benchmark train strips "
                         f"with cross-strip validation. Its full-frame probabilities are cleaned with "
                         f"the frozen persistence scale (flaca.topology, tau {topology.TAU_CONDITION:g}, "
                         f"chosen from the train masks before any holdout score); without the model "
                         f"files the flaca.condition engine takes over. Class 4 marks the stucco-lost "
                         f"zones (not mural).")
    else:
        cond_sentence = ("The condition map (flaca.condition) assigns every paint-region pixel to "
                         "intact / loss-to-plaster / dark patch / white deposit by nearest prototype in "
                         "shadow-corrected colour plus local texture; the stucco-lost zones count as loss.")
    if "colour_model" in metrics and metrics["colour_model"].get("method") == "tomato":
        colour_sentence = tomato_colour_sentence(metrics["colour_model"], res.model)
    elif "colour_model" in metrics:
        cm = metrics["colour_model"]
        cleaned = (f" Its full-frame probabilities are cleaned with the frozen persistence scale "
                   f"(tau {cm['cleanup_tau']:g}), and not paint (0) is applied only where the "
                   f"cleaned condition map is not intact."
                   if "cleanup_tau" in cm else "")
        colour_sentence = (f"Color classes are the learned palette (flaca.pixel_model colour layer, "
                           f"{cm['algorithm']}, SLIC {cm['slic_size']}, item E-10): five pigment ids "
                           f"(1 darker blue, 2 lighter blue, 3 turquoise, 4 light brown, "
                           f"5 dark brown/red) predicted per pixel on the 43 feature bank, trained "
                           f"only on intact paint with a paint colour in the two train strips.{cleaned} "
                           f"Ids 1-5 are written only where the adopted condition map calls the paint "
                           f"intact; loss, stains and not-mural are not paint (0). 02_colors.png and "
                           f"labels/colour.png use this one consistent palette; the percentages are "
                           f"of the frame. The scene step (flaca.scene, {res.model}) still provides "
                           f"the wall mask and the painted shapes.")
    else:
        colour_sentence = (f"Color classes are scene-aware (flaca.scene, engine: {res.model}): scene regions come from "
                           f"clustering DINOv2 patch features (k={res.k}), the lightness is shadow-corrected "
                           f"(L' = L minus the smooth shading estimate, sigma = max(w,h)/40), each region is split "
                           f"into 1-3 colour classes in (L', a*, b*), and the painted bands - horizontal strips "
                           f"dominated by one paint family, found from the row profile of the paint fraction - are "
                           f"their own classes, worn paint included. The top and bottom zones, where the "
                           f"stucco is completely lost, are part of the wall (checked by the person), not a "
                           f"ceiling or a floor: they are excluded from the colour percentages, which are "
                           f"relative to the painted wall only (wall = {res.wall_share_pct:.1f} % of the "
                           f"photo).")
    pdf.para(f"{colour_sentence} {cond_sentence} "
             f"The shapes (flaca.painted_shapes) outline the painted shapes - the bands, the "
             f"scallops, the figures and the stucco-lost edges - each as a contour of its "
             f"paint-family mask, so the outlines follow the real painted boundaries. The "
             f"geometry page shows only a lightness-based illumination estimate so far.")
    for f, title in (("01_original.jpg", "Photo"), ("02_colors.png", "Color classes"),
                     ("02_scene.png", "Scene regions"), ("03_condition.png", "Condition"),
                     ("04_shapes.png", "Shapes"), ("05_geometry.png", "Geometry and illumination")):
        pdf.add_page()
        pdf.heading(title, size=13)
        pdf.image(str(out / f), w=180)
    pdf.add_page()
    pdf.heading("Shares", size=13)
    if metrics.get("colors_learned"):
        pdf.line_text("The colour palette percentages are of the frame (0 = not paint: plaster, "
                      "stains, not mural); the condition map counts the stucco-lost zones as not "
                      "mural.", size=9, h=5)
        pdf.line_text("", h=3)
        for c in metrics["colors_learned"]:
            pdf.line_text(f"{c['id']}  {c['name']}  {c['hex']}  {c['percent']:.1f} % of the frame", size=9, h=5)
    else:
        pdf.line_text(f"Percentages are of the painted wall only (wall = {res.wall_share_pct:.1f} % of the "
                      f"photo; the stucco-lost zones are excluded from the colour percentages and "
                      f"counted as loss on the condition map).", size=9, h=5)
        pdf.line_text("", h=3)
        for c in metrics["colors"]:
            pdf.line_text(f"{c['label']}  {c['name']}  {c['hex']}  {c['munsell']}  {c['percent']:.1f} %", size=9, h=5)
    cond_m = metrics["condition"]
    pdf.line_text("", h=3)
    cond_basis = ("% of the frame" if lspec else
                  "% of the mapped wall surface (the painted "
                  "regions plus the stucco-lost zones, which count as loss)")
    pdf.line_text(f"Condition ({cond_m['model']}), {cond_basis}:", size=9, h=5)
    for k, v in cond_m["percent"].items():
        pdf.line_text(f"  {k}: {v:.1f} %", size=9, h=5)
    for r in metrics["condition_regions"]:
        pdf.line_text(f"{r['region']}: {r['intact_pct']:.1f} % still painted, "
                      f"{r['loss_pct']:.1f} % lost to plaster, {r['dark_pct']:.1f} % dark, "
                      f"{r['white_pct']:.1f} % white ({r['percent_of_wall']:.1f} % of the wall)",
                      size=9, h=5)
    (out / "report.pdf").write_bytes(pdf.output_bytes())
    print(json.dumps({k: metrics[k] for k in ("seconds_total", "peak_memory_mb", "shapes")}, indent=None))


if __name__ == "__main__":
    main()
