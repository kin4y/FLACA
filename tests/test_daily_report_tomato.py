"""Wiring tests for the opt-in ToMATo palette in tools/daily_report.py
(item E-16).

With --tomato-colour and a saved FLACA_MODELS_DIR/tomato-colour-v1, 02
and labels/colour.png come from the discovered palette (nearest
surviving mode in the frozen scaled CIELab space, the one-hot mode
scores cleaned at the unchanged tau 2, colour 0 only off the final
intact mask) while the condition layer is untouched: labels/condition.png
is byte-identical to the no-flags report. Without the model files the
flag falls back to the default colour layer, and an unflagged report
ignores the model entirely.
"""
import importlib.util
import json
import os
import sys

import joblib  # noqa: F401  (kept so the archive format matches the trainer)
import numpy as np
import pytest
from PIL import Image

import flaca.features as features
import synth
from flaca import tomato_colour as tc, topology
from flaca.io import load_picture

try:
    from pypdf import PdfReader
    HAVE_PYPDF = True
except ImportError:      # pypdf is not a test-image dependency; the
    HAVE_PYPDF = False  # PDF text test skips without it

HERE = os.path.dirname(os.path.abspath(__file__))
DAILY_REPORT = os.path.join(HERE, "..", "tools", "daily_report.py")


def _load_daily_report():
    spec = importlib.util.spec_from_file_location("daily_report_tomato_test",
                                                  DAILY_REPORT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


daily = _load_daily_report()


def _save_photo(directory):
    rgb = synth.plaster_photo(w=240, h=180)
    p = os.path.join(str(directory), "photo.jpg")
    Image.fromarray(rgb).save(p, quality=95)
    return p


def _run_report(photo, out, monkeypatch, extra=()):
    features.reset()
    old_argv = sys.argv
    sys.argv = ["daily_report.py", "--image", photo, "--out", out, *extra]
    try:
        daily.main()
    finally:
        sys.argv = old_argv
        features.reset()
    with open(os.path.join(out, "metrics.json")) as f:
        return json.load(f)


def _save_tomato_model(models_root, n_modes=2):
    """A hand-made discovered palette (two a* modes) with a fully
    valid frozen spec - the test container has no GUDHI to fit one."""
    mean = [0.0, 100.0, 10.0]
    std = [30.0, 10.0, 10.0]
    ms = [[0.0, -1.0, 0.0], [0.0, 1.0, 0.0]][:n_modes]
    spec = {
        "version": tc.TOMATO_VERSION,
        "graph_type": tc.GRAPH_TYPE,
        "density_type": tc.DENSITY_TYPE,
        "k": tc.K, "k_dtm": tc.K_DTM, "dim": tc.DIM, "q": tc.Q,
        "max_sample": tc.MAX_SAMPLE, "seed": tc.SEED,
        "std_floor": tc.STD_FLOOR,
        "n_sampled": 1000, "n_intact_train": 5000,
        "n_modes": n_modes, "merge_threshold": 1.5,
        "mean": mean, "std": std,
        "modes_scaled": ms,
        "modes_lab": [[mean[c] + std[c] * v for c, v in enumerate(row)]
                      for row in ms],
    }
    model = {"modes_scaled": np.array(ms, np.float64),
             "mean": np.array(mean, np.float64),
             "std": np.array(std, np.float64),
             "threshold": 1.5}
    tc.save_tomato_model(model, spec,
                         os.path.join(models_root, tc.TOMATO_VERSION))


def test_unflagged_report_ignores_the_tomato_model(tmp_path, monkeypatch):
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path / "models"))
    _save_tomato_model(str(tmp_path / "models"))
    photo = _save_photo(tmp_path)
    metrics = _run_report(photo, str(tmp_path / "out"), monkeypatch)
    assert metrics["labels_model"] == "engine"
    assert "tomato" not in metrics["labels_model"]
    assert "colour_model" not in metrics
    assert metrics["condition"]["model"] == "scene+texture v1"


def test_tomato_flag_without_the_model_falls_back_to_the_default(tmp_path,
                                                                 monkeypatch):
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path / "models"))
    photo = _save_photo(tmp_path)
    metrics = _run_report(photo, str(tmp_path / "out"), monkeypatch,
                          extra=("--tomato-colour",))
    assert metrics["labels_model"] == "engine"
    assert "colour_model" not in metrics


def test_tomato_flag_with_a_stale_spec_falls_back_to_the_default(
        tmp_path, monkeypatch):
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path / "models"))
    _save_tomato_model(str(tmp_path / "models"))
    sp = os.path.join(str(tmp_path / "models"), tc.TOMATO_VERSION,
                      "spec.json")
    with open(sp) as f:
        spec = json.load(f)
    spec["k"] = tc.K - 1          # fitted with a different frozen k
    with open(sp, "w") as f:
        json.dump(spec, f)
    photo = _save_photo(tmp_path)
    metrics = _run_report(photo, str(tmp_path / "out"), monkeypatch,
                          extra=("--tomato-colour",))
    assert metrics["labels_model"] == "engine"
    assert "colour_model" not in metrics


def test_tomato_palette_drives_02_and_the_colour_labels(tmp_path, monkeypatch):
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path / "models"))
    _save_tomato_model(str(tmp_path / "models"))
    photo = _save_photo(tmp_path)
    out = str(tmp_path / "out")
    metrics = _run_report(photo, out, monkeypatch, extra=("--tomato-colour",))

    # the discovered palette is reported
    assert metrics["labels_model"].startswith("engine + tomato-colour-v1 (2")
    cm = metrics["colour_model"]
    assert cm["method"] == "tomato" and cm["n_modes"] == 2
    assert cm["cleanup_tau"] == topology.TAU_COLOUR
    assert [m["name"] for m in cm["modes"]] == ["mode 1", "mode 2"]
    # the swatches are the mean ABSOLUTE lightness of the pixels each
    # mode owns: the fitted residual L' (mean 0 in this model) must
    # not clip the palette to near-black (review E-16-1 F1)
    for m in cm["modes"]:
        hexc = m["hex"].lstrip("#")
        r, g, b = (int(hexc[i:i + 2], 16) for i in (0, 2, 4))
        assert (r + g + b) / 3 > 60, m
    assert [c["name"] for c in metrics["colors_learned"]] == \
        ["not paint", "mode 1", "mode 2"]
    assert os.path.exists(os.path.join(out, "02_colors.png"))

    cond = np.array(Image.open(os.path.join(out, "labels", "condition.png")))
    colour = np.array(Image.open(os.path.join(out, "labels", "colour.png")))
    # the colour contract: one id per intact pixel, none off it
    assert ((colour > 0) & (cond != 1)).sum() == 0
    assert ((cond == 1) & (colour == 0)).sum() == 0
    assert set(np.unique(colour)) <= {0, 1, 2}

    # the written grid is the unchanged tau-2 cleanup of the one-hot
    # mode scores (in the same scaled space) masked by the final intact
    # mask - item E-16's contract
    pic = load_picture(photo)
    rgb = pic.rgb
    lp, a, b = tc.shadow_cielab_grids(rgb)
    model, spec = tc.tomato_load()
    assert spec["n_modes"] == 2
    assign = tc.assign_nearest_full(lp, a, b, model)
    one = tc.mode_one_hot(assign, 2)
    want = topology.clean_layer(one, [1, 2], topology.TAU_COLOUR,
                                unknown="argmax").astype(np.uint8)
    assert np.array_equal(colour, np.where(cond == 1, want, 0).astype(np.uint8))


def test_tomato_run_keeps_condition_labels_byte_identical(tmp_path,
                                                          monkeypatch):
    # item E-16: the condition layer is untouched, so the tomato run's
    # labels/condition.png is byte-identical to the no-flags report
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path / "models"))
    _save_tomato_model(str(tmp_path / "models"))
    photo = _save_photo(tmp_path)
    _run_report(photo, str(tmp_path / "out_default"), monkeypatch)
    _run_report(photo, str(tmp_path / "out_tomato"), monkeypatch,
                extra=("--tomato-colour",))
    with open(str(tmp_path / "out_default" / "labels" / "condition.png"),
              "rb") as f:
        a = f.read()
    with open(str(tmp_path / "out_tomato" / "labels" / "condition.png"),
              "rb") as f:
        b = f.read()
    assert a == b


def test_tomato_pdf_sentence_uses_the_frozen_constants():
    # review E-16-1 F2: the PDF recipe comes from flaca.tomato_colour's
    # constants, not stale literals
    cm = {"n_modes": 5, "merge_threshold": 6.68352183078834,
          "cleanup_tau": topology.TAU_COLOUR}
    s = daily.tomato_colour_sentence(cm, "scene+texture v1")
    for expect in (f"k={tc.K},", f"k_DTM={tc.K_DTM},", f"dim {tc.DIM},",
                   f"q {tc.Q};", f"seed {tc.SEED},",
                   f"at most {tc.MAX_SAMPLE:,} pixels", "6.684"):
        assert expect in s, expect
    assert "k=10" not in s      # the stale literal the review caught


@pytest.mark.skipif(not HAVE_PYPDF, reason="pypdf not installed")
def test_tomato_report_pdf_carries_the_frozen_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path / "models"))
    _save_tomato_model(str(tmp_path / "models"))
    photo = _save_photo(tmp_path)
    out = str(tmp_path / "out")
    _run_report(photo, out, monkeypatch, extra=("--tomato-colour",))
    with open(os.path.join(out, "report.pdf"), "rb") as f:
        text = " ".join((page.extract_text() or "")
                        for page in PdfReader(f).pages).split()
    text = " ".join(text)
    assert f"k={tc.K}, k_DTM={tc.K_DTM}" in text
    assert f"seed {tc.SEED}, at most {tc.MAX_SAMPLE:,} pixels" in text
