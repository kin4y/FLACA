"""Tests for tools/train_tomato_colour.py (item E-16).

The frozen fit needs GUDHI and the benchmark photo, so it is not run
here; the pure helpers (the display-size rule and the per-mode train
counts) are.
"""
import importlib.util
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TRAINER = os.path.join(HERE, "..", "tools", "train_tomato_colour.py")


def _load_trainer():
    spec = importlib.util.spec_from_file_location("train_tomato_colour_test",
                                                  TRAINER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


trainer = _load_trainer()


def test_display_size_keeps_the_longest_edge_at_1600():
    assert trainer.display_size(4032, 3024) == (1600, 1200)
    assert trainer.display_size(800, 600) == (800, 600)
    assert trainer.display_size(100, 4000) == (40, 1600)


def test_per_mode_train_counts_use_the_fit_mask():
    # review E-16-1 F4: the archived per-mode train evidence must be
    # confined to the intact TRAIN pixels - the same valid mask the
    # fit sampled from - and sum over them
    assign = np.array([[1, 1, 2],
                       [2, 1, 2],
                       [1, 2, 1]], np.int32)
    intact = np.ones((3, 3), bool)
    train = np.ones((3, 3), bool)
    counts = trainer.per_mode_train_counts(assign, intact, train, 2)
    assert counts == [5, 4]
    assert sum(counts) == int((intact & train).sum())

    # pixels outside the train strips, or not intact, are no evidence
    train[0, :] = False
    intact[2, 2] = False
    counts = trainer.per_mode_train_counts(assign, intact, train, 2)
    assert counts == [2, 3]
    assert sum(counts) == int((intact & train).sum())
    for c in counts:
        assert 0 <= c <= int((intact & train).sum())
