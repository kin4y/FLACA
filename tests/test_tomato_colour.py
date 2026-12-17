"""Tests for flaca.tomato_colour (item E-16).

The load/assign/cleanup path is pure NumPy, so it is fully tested here.
The fit tests need GUDHI (requirements-optional.txt) and skip without
it - the test image has no network, and the report's --tomato-colour
path is covered by tests/test_daily_report_tomato.py with a hand-made
saved model.
"""
import json
import os

import joblib
import numpy as np
import pytest

import synth
from flaca import scene, tomato_colour as tc

GUDHI = pytest.mark.skipif(not tc.gudhi_available(),
                           reason="GUDHI not installed")


# --------------------------------------------------------------------------------------
# The shadow-corrected CIELab space
# --------------------------------------------------------------------------------------

def test_shadow_cielab_grids_are_the_scene_shading_in_cie_units():
    rgb = synth.plaster_photo(w=64, h=48)
    lp, a, b = tc.shadow_cielab_grids(rgb)
    assert lp.shape == (48, 64) and lp.dtype == np.float64
    # the exact same arithmetic as flaca.scene, in CIE units
    lab = scene.lab_cv2(rgb).astype(np.float64).copy()
    lab[..., 0] -= scene.shading(lab.astype(np.float32))
    ciel = scene.cv2_lab_to_cielab(lab)
    assert np.array_equal(lp, ciel[..., 0])
    assert np.array_equal(a, ciel[..., 1])
    assert np.array_equal(b, ciel[..., 2])
    with pytest.raises(ValueError):
        tc.shadow_cielab_grids(rgb.astype(np.int16))


def test_cielab_to_rgb_neutral_stays_neutral_and_round_trips():
    r, g, b = tc.cielab_to_rgb((50.0, 0.0, 0.0))
    assert all(isinstance(v, int) and 0 <= v <= 255 for v in (r, g, b))
    assert abs(r - g) <= 1 and abs(g - b) <= 1
    # rgb -> cv2 Lab -> CIELab -> rgb is (nearly) the identity
    rgb = np.zeros((1, 1, 3), np.uint8)
    rgb[0, 0] = (200, 60, 90)
    ciel = scene.cv2_lab_to_cielab(scene.lab_cv2(rgb))[0, 0]
    back = tc.cielab_to_rgb(ciel)
    assert all(abs(x - y) <= 1 for x, y in zip(back, (200, 60, 90)))


def test_absolute_cielab_is_the_unshaded_lightness():
    rgb = synth.plaster_photo(w=64, h=48)
    ciel = tc.absolute_cielab(rgb)
    want = scene.cv2_lab_to_cielab(scene.lab_cv2(rgb))
    assert np.array_equal(ciel, want)
    # the L channel is the ABSOLUTE lightness, not the shadow residual;
    # a* and b* are identical in both spaces
    lp, a, b = tc.shadow_cielab_grids(rgb)
    assert not np.array_equal(ciel[..., 0], lp)
    assert np.array_equal(ciel[..., 1], a)
    assert np.array_equal(ciel[..., 2], b)


def test_mode_display_lab_uses_absolute_lstar_not_the_residual():
    # the fitted modes' L' is a NEGATIVE shadow residual (the
    # benchmark's sit at -2.25 to +1.01); the photo pixels' absolute
    # L* is a normal mid lightness. The swatch must come from the
    # photo (review E-16-1 F1).
    model = {"modes_scaled": np.array([[0.0, -1.0, 0.0], [0.0, 1.0, 0.0]]),
             "mean": np.array([-2.25, 100.0, 10.0]),
             "std": np.array([30.0, 10.0, 10.0])}
    assign = np.ones((4, 4), np.int32)          # mode 1 owns every pixel
    lab_abs = np.tile([60.0, 5.0, -5.0], (4, 4, 1))
    display = tc.mode_display_lab(assign, lab_abs, model, 2)
    # mode 1: the photo pixels' own absolute CIELab, not the residual
    assert np.allclose(display[0], [60.0, 5.0, -5.0])
    # rendered, the fitted mode (L' -2.25) is a dark near-black
    # maroon; the display colour is a normal mid tone - the regression
    # the review caught
    fitted = tc.cielab_to_rgb([-2.25, 100.0, 10.0])
    shown = tc.cielab_to_rgb(display[0])
    assert max(fitted) < 110
    assert sum(shown) > 3 * sum(fitted)
    assert sum(shown) / 3 > 100
    # mode 2 owns no pixel: fallback at the mean labelled L* (60) with
    # its fitted a*, b* (110, 10)
    assert np.allclose(display[1], [60.0, 110.0, 10.0])
    # nothing labelled at all: everything falls back at L* 50 with
    # the fitted a*, b* (90, 10 for mode 1)
    d0 = tc.mode_display_lab(np.zeros((4, 4), np.int32), lab_abs, model, 1)
    assert np.allclose(d0[0], [50.0, 90.0, 10.0])


# --------------------------------------------------------------------------------------
# The train sample and the frozen scaling
# --------------------------------------------------------------------------------------

def test_sample_indices_full_set_when_it_fits():
    valid = np.zeros(100, bool)
    valid[::2] = True
    assert list(tc.sample_indices(valid, max_px=50)) == list(range(0, 100, 2))


def test_sample_indices_is_deterministic_and_capped():
    valid = np.zeros(1000, bool)
    valid[::3] = True
    a = tc.sample_indices(valid, max_px=100)
    b = tc.sample_indices(valid, max_px=100)
    assert a.shape == (100,) and a.dtype.kind in "iu"
    assert np.array_equal(a, b)              # deterministic (seed 42)
    assert np.all(np.diff(a) > 0)            # sorted
    assert bool(valid[a].all())              # all sampled pixels valid
    c = tc.sample_indices(valid, max_px=100, seed=7)
    assert not np.array_equal(a, c)          # the seed matters


def test_scale_round_trip_and_the_std_floor():
    x = np.array([[0.0, 10.0, -5.0], [10.0, 10.0, 5.0]])
    mean, std = tc.scale_fit(x)
    assert np.allclose(mean, [5.0, 10.0, 0.0])
    assert np.allclose(std, [5.0, tc.STD_FLOOR, 5.0])   # the flat channel
    y = tc.scale_points(x, mean, std)
    assert np.allclose(tc.unscale_points(y, mean, std), x)
    assert (y[:, 1] == 0).all()              # the flat channel scales to 0
    with pytest.raises(ValueError):
        tc.scale_fit(np.zeros((0, 3)))


# --------------------------------------------------------------------------------------
# The persistence threshold
# --------------------------------------------------------------------------------------

def test_merge_threshold_is_the_midpoint_of_the_largest_prominence_gap():
    # prominences 1, 3, 5, 9: the largest gap is between 5 and 9, so
    # the threshold is its midpoint (item E-16: never n_clusters)
    diagram = np.array([[11.0, 10.0], [13.0, 10.0], [15.0, 10.0],
                        [29.0, 20.0]])
    assert tc.merge_threshold_from_diagram(diagram) == 7.0
    # ties go to the first largest gap (np.argmax's rule)
    # prominences 1, 2, 4, 5: gaps 1, 2, 1 -> midpoint of 2 and 4
    d2 = np.array([[2.0, 1.0], [2.0, 0.0], [4.0, 0.0], [6.0, 1.0]])
    assert tc.merge_threshold_from_diagram(d2) == 3.0
    # fewer than two finite points: no gap, nothing merges
    assert tc.merge_threshold_from_diagram(np.zeros((0, 2))) == 0.0
    assert tc.merge_threshold_from_diagram(np.array([[1.0, 0.0]])) == 0.0


# --------------------------------------------------------------------------------------
# Inference: nearest surviving mode in the scaled space
# --------------------------------------------------------------------------------------

def test_assign_nearest_uses_the_scaled_space_and_breaks_ties_low():
    model = {"modes_scaled": np.array([[0.0, -1.0, 0.0], [0.0, 1.0, 0.0],
                                       [2.0, 0.0, 0.0]]),
             "mean": np.zeros(3), "std": np.ones(3)}
    # nearest in the scaled space
    x = np.array([[0.0, -0.9, 0.0], [0.0, 0.9, 0.0]])
    assert list(tc.assign_nearest(x, model)) == [1, 2]
    # a tie goes to the lower id
    assert list(tc.assign_nearest(np.array([[0.0, 0.0, 0.0]]), model)) == [1]
    # a flat (3n,) grid is accepted
    assert list(tc.assign_nearest(np.array([0.0, 0.9, 0.0]), model)) == [2]

    # anisotropic scaling moves the Voronoi borders: with std 5 on the
    # a* channel the raw point (1.5, 4, 0) is raw-nearest mode 2, but in
    # the scaled space (1.5, 0.8, 0) it is nearest mode 3
    model2 = dict(model, std=np.array([1.0, 5.0, 1.0]))
    assert list(tc.assign_nearest(np.array([[1.5, 4.0, 0.0]]), model2)) == [3]


def test_mode_one_hot():
    assign = np.array([[1, 2], [2, 1]], np.int32)
    one = tc.mode_one_hot(assign, 2)
    assert one.shape == (2, 2, 2) and one.dtype == np.float32
    assert one[0, 0].tolist() == [1.0, 0.0]
    assert one[0, 1].tolist() == [0.0, 1.0]
    assert one[1, 0].tolist() == [0.0, 1.0]
    assert one[1, 1].tolist() == [1.0, 0.0]
    # extra columns are allowed, ids outside 1..n_modes are not
    assert tc.mode_one_hot(assign, 3).shape == (2, 2, 3)
    with pytest.raises(ValueError):
        tc.mode_one_hot(assign, 1)


# --------------------------------------------------------------------------------------
# The saved model
# --------------------------------------------------------------------------------------

def _spec(n_modes=2, **over):
    mean = [0.0, 100.0, 10.0]
    std = [30.0, 10.0, 10.0]
    ms = [[0.0, -1.0, 0.0], [0.0, 1.0, 0.0]][:n_modes]
    s = {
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
    s.update(over)
    return s


def _model(n_modes=2):
    return {"modes_scaled": np.array([[0.0, -1.0, 0.0],
                                      [0.0, 1.0, 0.0]])[:n_modes],
            "mean": np.array([0.0, 100.0, 10.0]),
            "std": np.array([30.0, 10.0, 10.0]),
            "threshold": 1.5}


def _save(tmp_path, monkeypatch, spec, model=None):
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path))
    tc.save_tomato_model(_model() if model is None else model, spec)


def test_save_load_round_trip(tmp_path, monkeypatch):
    spec = _spec()
    _save(tmp_path, monkeypatch, spec)
    assert tc.tomato_status()["available"] is True
    model, loaded_spec = tc.tomato_load()
    assert loaded_spec == json.loads(json.dumps(spec))
    assert np.array_equal(model["modes_scaled"], _model()["modes_scaled"])
    assert model["mean"].tolist() == [0.0, 100.0, 10.0]
    assert model["std"].tolist() == [30.0, 10.0, 10.0]
    assert model["threshold"] == 1.5


def test_stale_frozen_settings_are_refused(tmp_path, monkeypatch):
    for key, bad in (("k", tc.K - 1), ("k_dtm", tc.K_DTM + 1),
                     ("seed", tc.SEED + 1), ("max_sample", tc.MAX_SAMPLE + 1),
                     ("graph_type", "grid"), ("density_type", "DTM"),
                     ("dim", 2), ("q", 1), ("version", "tomato-colour-v0")):
        spec = _spec()
        spec[key] = bad
        _save(tmp_path, monkeypatch, spec)
        assert tc.tomato_load() is None, key
        assert tc.tomato_status()["available"] is False


def test_invalid_scaling_threshold_and_modes_are_refused(tmp_path, monkeypatch):
    cases = {
        "std zero": dict(std=[30.0, 0.0, 10.0]),
        "std nan": dict(std=[30.0, float("nan"), 10.0]),
        "threshold negative": dict(merge_threshold=-0.1),
        "threshold nan": dict(merge_threshold=float("nan")),
        "modes rows": dict(modes_scaled=[[0.0, -1.0, 0.0],
                                         [0.0, 1.0, 0.0],
                                         [1.0, 0.0, 0.0]]),
        "modes columns": dict(modes_scaled=[[0.0, -1.0]]),
        "n_modes bool": dict(n_modes=True),
    }
    for name, over in cases.items():
        _save(tmp_path, monkeypatch, _spec(**over))
        assert tc.tomato_load() is None, name


def test_non_object_spec_and_torn_files_are_absent(tmp_path, monkeypatch):
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path))
    d = tc.tomato_model_dir()
    os.makedirs(d, exist_ok=True)
    # valid JSON that is not an object (null, then an array)
    for value in (None, [1, 2, 3]):
        with open(os.path.join(d, "spec.json"), "w") as f:
            json.dump(value, f)
        with open(os.path.join(d, "model.joblib"), "wb") as f:
            f.write(b"")
        assert tc.tomato_load() is None, value
    # a corrupt model file (valid spec)
    _save(tmp_path, monkeypatch, _spec())
    assert tc.tomato_load() is not None
    with open(os.path.join(d, "model.joblib"), "wb") as f:
        f.write(b"not a joblib archive")
    assert tc.tomato_load() is None
    # a missing model file (valid spec alone)
    _save(tmp_path, monkeypatch, _spec())
    os.remove(os.path.join(d, "model.joblib"))
    assert tc.tomato_load() is None


def test_loaded_model_array_checks(tmp_path, monkeypatch):
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path))
    d = tc.tomato_model_dir()
    _save(tmp_path, monkeypatch, _spec())
    bad = {
        "1-D modes": dict(_model(), modes_scaled=np.zeros(2)),
        "std 2-D": dict(_model(), std=np.zeros((1, 3))),
        "threshold bool": dict(_model(), threshold=True),
        "no threshold": {k: v for k, v in _model().items()
                         if k != "threshold"},
    }
    for name, model in bad.items():
        joblib.dump(model, os.path.join(d, "model.joblib"))
        assert tc.tomato_load() is None, name
    # a model file that unpacks to a non-dict
    joblib.dump("a string", os.path.join(d, "model.joblib"))
    assert tc.tomato_load() is None


def test_zero_std_negative_threshold_and_bad_conversion_are_refused(
        tmp_path, monkeypatch):
    # review E-16-1 F3: the archive alone must be valid - a zero std
    # divides by zero at assignment, a negative threshold is no
    # persistence-gap midpoint, non-numeric arrays cannot be used
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path))
    d = tc.tomato_model_dir()
    _save(tmp_path, monkeypatch, _spec())
    bad = {
        "std zero": dict(_model(), std=np.array([0.0, 10.0, 10.0])),
        "std negative": dict(_model(), std=np.array([30.0, -1.0, 10.0])),
        "threshold negative": dict(_model(), threshold=-1.0),
        "modes not numeric": dict(
            _model(), modes_scaled=[["a", "b", "c"], ["d", "e", "f"]]),
    }
    for name, model in bad.items():
        joblib.dump(model, os.path.join(d, "model.joblib"))
        assert tc.tomato_load() is None, name
        assert tc.tomato_status()["available"] is False, name
    # the untouched pair loads again
    joblib.dump(_model(), os.path.join(d, "model.joblib"))
    assert tc.tomato_load() is not None


def test_spec_archive_mismatches_are_refused(tmp_path, monkeypatch):
    # review E-16-1 F3: the archive must agree with the spec - the
    # spec check alone cannot catch a tampered archive, the archive
    # check alone cannot catch a rewritten spec
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path))
    d = tc.tomato_model_dir()
    _save(tmp_path, monkeypatch, _spec())
    base = _model()
    bad = {
        "one row short": dict(base,
                              modes_scaled=base["modes_scaled"][:1]),
        "extra row": dict(base, modes_scaled=np.vstack(
            [base["modes_scaled"], np.zeros((1, 3))])),
        "mode values moved": dict(base,
                                  modes_scaled=base["modes_scaled"] + 0.1),
        "mean moved": dict(base, mean=np.array([1.0, 100.0, 10.0])),
        "std moved": dict(base, std=np.array([31.0, 10.0, 10.0])),
        "threshold moved": dict(base, threshold=9.9),
    }
    for name, model in bad.items():
        joblib.dump(model, os.path.join(d, "model.joblib"))
        assert tc.tomato_load() is None, name
        assert tc.tomato_status()["available"] is False, name
    # the untouched pair still loads
    joblib.dump(base, os.path.join(d, "model.joblib"))
    assert tc.tomato_load() is not None
    assert tc.tomato_status()["available"] is True


# --------------------------------------------------------------------------------------
# The fit (GUDHI)
# --------------------------------------------------------------------------------------

def test_fit_tomato_requires_gudhi(monkeypatch):
    monkeypatch.setattr(tc, "gudhi_available", lambda: False)
    with pytest.raises(RuntimeError):
        tc.fit_tomato(np.zeros((tc.K + 5, 3)))


@GUDHI
def test_fit_tomato_refuses_too_few_points():
    with pytest.raises(ValueError):
        tc.fit_tomato(np.zeros((tc.K - 1, 3)))
    with pytest.raises(ValueError):
        tc.fit_tomato(np.zeros(3))


@GUDHI
def test_fit_tomato_finds_the_two_blob_modes():
    rng = np.random.default_rng(0)
    xa = rng.normal((0.0, -10.0, 0.0), 0.5, (200, 3))
    xb = rng.normal((0.0, 10.0, 0.0), 0.5, (200, 3))
    m = tc.fit_tomato(np.vstack([xa, xb]))
    assert m["meta"]["n_clusters"] == 2
    # each blob's centroid is claimed by a mode (within ~3 std)
    lab = m["modes_lab"]
    for cen in (np.array([0.0, -10.0, 0.0]), np.array([0.0, 10.0, 0.0])):
        assert np.linalg.norm(lab - cen, axis=1).min() < 3.0
    # the modes come back in CIELab (unscaled), the threshold finite
    assert np.all(np.isfinite(lab)) and np.isfinite(m["threshold"])
