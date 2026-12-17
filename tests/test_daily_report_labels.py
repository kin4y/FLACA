"""Tests for the scorer's contract labels in tools/daily_report.py.

The mapping is checked on a hand-made scene + condition pair (no engine
needed, so it runs anywhere), and end to end on the synthetic red-band
photo through the real no-DINOv2 fallback (the tests/test_condition.py
convention: model dir hidden, so the scene's k-means fallback runs).
"""
import importlib.util
import os
import tempfile
from types import SimpleNamespace

import numpy as np

from flaca import condition
from flaca.condition import BG, DARK, INTACT, LOSS, WHITE

HERE = os.path.dirname(os.path.abspath(__file__))
DAILY_REPORT = os.path.join(HERE, "..", "tools", "daily_report.py")


def _load_daily_report():
    """tools/ is not a package; load the script by path so the mapping
    function is importable without changing the repo layout."""
    spec = importlib.util.spec_from_file_location("daily_report_under_test", DAILY_REPORT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


daily = _load_daily_report()


def _scene(wall, class_labels, n_classes):
    classes = [SimpleNamespace(index=i, excluded=False) for i in range(n_classes)]
    return SimpleNamespace(classes=classes, class_labels=class_labels, wall_mask=wall)


def test_contract_labels_mapping():
    """Every rule of the contract on a 6x6 grid with one pixel per case."""
    h = w = 6
    wall = np.ones((h, w), bool)
    wall[:2, :] = False                      # a stucco-lost strip on top
    cl = np.zeros((h, w), np.int32)          # condition labels
    cl[2, 2] = INTACT
    cl[3, 3] = LOSS
    cl[4, 4] = DARK
    cl[5, 5] = WHITE
    # the remaining wall pixels stay BG: bare plaster
    class_labels = np.zeros((h, w), np.int32)
    class_labels[2, 2] = 0
    class_labels[3, 3] = 1
    class_labels[4, 4] = 0
    class_labels[5, 5] = 1
    scene = _scene(wall, class_labels, 2)

    cond_grid, colour_grid, shares = daily.contract_labels(scene, SimpleNamespace(labels=cl))

    assert cond_grid.shape == (h, w) and cond_grid.dtype == np.uint8
    assert colour_grid.shape == (h, w) and colour_grid.dtype == np.uint8

    expected_c = np.full((h, w), 2, np.uint8)   # wall default: bare plaster is loss
    expected_c[:2, :] = 4                       # stucco-lost: not mural
    expected_c[2, 2] = 1                        # intact
    expected_c[3, 3] = 2                        # loss
    expected_c[4, 4] = 3                        # dark patch
    expected_c[5, 5] = 3                        # white deposit, same contract class
    assert np.array_equal(cond_grid, expected_c)

    # colour: only the INTACT pixel gets a class id (class 0 -> id 1);
    # class 1 has no intact pixel, so id 2 never appears
    expected_k = np.zeros((h, w), np.uint8)
    expected_k[2, 2] = 1
    assert np.array_equal(colour_grid, expected_k)

    # shares are of the whole frame, in %
    assert shares["condition"] == {"0": 0.0, "1": round(1 / 36 * 100, 2),
                                   "2": round(21 / 36 * 100, 2), "3": round(2 / 36 * 100, 2),
                                   "4": round(12 / 36 * 100, 2)}
    assert shares["colour"] == {"1": round(1 / 36 * 100, 2)}


def test_contract_labels_shape_mismatch_is_rejected():
    wall = np.ones((4, 4), bool)
    scene = _scene(wall, np.zeros((4, 4), np.int32), 1)
    cl = np.zeros((3, 3), np.int32)
    try:
        daily.contract_labels(scene, SimpleNamespace(labels=cl))
        raise AssertionError("expected a ValueError for the size mismatch")
    except ValueError:
        pass


def _fallback_scene_condition(image):
    """scene + condition with the model file hidden, so the fallback runs."""
    import flaca.features as features
    import flaca.scene as scene

    old = os.environ.get("FLACA_MODELS_DIR")
    os.environ["FLACA_MODELS_DIR"] = tempfile.mkdtemp()
    features.reset()
    try:
        sres = scene.scene_map(image)
        cres = condition.condition_map(image, sres)
        return sres, cres
    finally:
        features.reset()
        if old is None:
            os.environ.pop("FLACA_MODELS_DIR", None)
        else:
            os.environ["FLACA_MODELS_DIR"] = old


def test_contract_labels_end_to_end_fallback():
    """scene + condition + contract labels on the synthetic red band
    (the test_condition image: band with two loss windows)."""
    from test_condition import condition_image

    img = condition_image()
    sres, cres = _fallback_scene_condition(img)
    cond_grid, colour_grid, shares = daily.contract_labels(sres, cres)

    h, w = cres.labels.shape
    assert cond_grid.shape == (h, w) and cond_grid.dtype == np.uint8
    assert colour_grid.shape == (h, w) and colour_grid.dtype == np.uint8
    assert set(np.unique(cond_grid)) <= {0, 1, 2, 3, 4}

    # the engine found real paint and real loss on this photo
    assert (cres.labels == INTACT).any()
    assert (cres.labels == LOSS).any()

    wall = sres.wall_mask
    # not-mural is exactly the stucco-lost zone (outside the wall mask),
    # and every wall pixel carries one of the four condition classes
    assert np.array_equal(cond_grid == 4, ~wall)
    assert np.array_equal((cond_grid >= 1) & (cond_grid <= 3), wall)

    # each colour id is exactly one scene class, written only on that
    # class's INTACT pixels (nothing else is paint)
    intact_wall = (cres.labels == INTACT) & wall
    for c in sres.classes:
        m = (sres.class_labels == c.index) & intact_wall
        assert np.array_equal(colour_grid == (c.index + 1), m)

    # shares add up to the frame; intact paint is labelled
    assert abs(sum(shares["condition"].values()) - 100.0) < 0.05
    assert shares["condition"]["1"] > 0.0
    assert 0.0 < sum(shares["colour"].values()) < 100.0
