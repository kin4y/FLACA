"""Tests for flaca.condition_fusion (item E-20).

No torch needed: the meta-classifier, the row-chunked prediction and the
guarded loader are pure sklearn/numpy. The DINO base model's channels
are exercised by the report wiring tests (tests/test_daily_report_fusion.py)
and the trainer tests (tests/test_train_condition_fusion.py).
"""
import json
import os

import joblib
import numpy as np
import pytest

import flaca.condition_fusion as cf
import flaca.pixel_features as pf
from flaca import pixel_model as pm

META_CLASSES = cf.META_CLASSES


def _toy_base_file(directory, name, payload=b"toy-base-model-bytes",
                   spec_payload=b'{"version": "toy"}'):
    d = os.path.join(directory, name)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "model.joblib"), "wb") as f:
        f.write(payload)
    with open(os.path.join(d, "spec.json"), "wb") as f:
        f.write(spec_payload)
    return os.path.join(d, "model.joblib")


def _toy_meta(X=None, y=None, n=800):
    """A meta-model in the FROZEN recipe (the loader's contract) on 8
    channels with all four classes."""
    rng = np.random.default_rng(0)
    if X is None:
        X = rng.normal(size=(n, cf.N_CHANNELS)).astype(np.float32)
    if y is None:
        y = (np.arange(n) % 4).astype(np.int32) + 1
    return cf.fit_meta(X, y)


def _save_fusion(models_dir, meta=None, bases=None, spec=None):
    """A loadable fusion model under models_dir: the meta classifier plus
    the spec pinning the two base digests (computed from the files that
    _toy_base_file wrote)."""
    if meta is None:
        meta = _toy_meta()
    if bases is None:
        bases = {}
        for name, _ in cf.BASES:
            bases[name] = {"model_sha256": cf.base_model_sha256(name),
                           "spec_sha256": cf.base_spec_sha256(name)}
    d = os.path.join(models_dir, cf.FUSION_VERSION)
    os.makedirs(d, exist_ok=True)
    joblib.dump(meta, os.path.join(d, "model.joblib"))
    if spec is None:
        spec = cf.spec_block(bases, {}, {}, 100, {1: 25, 2: 25, 3: 25, 4: 25},
                             "photo.jpg", (100, 100))
    with open(os.path.join(d, "spec.json"), "w") as f:
        json.dump(spec, f)
    return spec


def _setup_models(tmp_path):
    models = str(tmp_path / "models")
    for name, _ in cf.BASES:
        _toy_base_file(models, name)
    monkey = None
    return models


def test_fit_meta_is_the_fixed_recipe(tmp_path, monkeypatch):
    # the meta is ONE class-balanced multinomial logistic with the frozen
    # hyperparameters (seed 42, C=1, max_iter 2000) - the item forbids
    # tuning it on holdout scores, so the recipe is stamped, not chosen
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path / "models"))
    rng = np.random.default_rng(1)
    X = rng.normal(size=(1200, cf.N_CHANNELS)).astype(np.float32)
    y = (np.arange(1200) % 4).astype(np.int32) + 1
    clf = cf.fit_meta(X, y)
    assert clf.C == cf.META_C
    assert clf.class_weight == cf.META_CLASS_WEIGHT
    assert clf.random_state == cf.SEED
    assert clf.max_iter == cf.META_MAX_ITER
    assert clf.solver == cf.META_SOLVER
    assert clf.l1_ratio == cf.META_L1_RATIO
    assert list(clf.classes_) == list(META_CLASSES)
    assert clf.n_features_in_ == cf.N_CHANNELS
    # deterministic: a second fit on the same rows is identical
    clf2 = cf.fit_meta(X, y)
    assert np.array_equal(clf.coef_, clf2.coef_)
    assert np.array_equal(clf.intercept_, clf2.intercept_)


def test_predict_proba_rows_is_chunk_exact(tmp_path, monkeypatch):
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path / "models"))
    meta = _toy_meta()
    rng = np.random.default_rng(2)
    h, w = 37, 51     # neither divides the 128-row chunk
    p1 = rng.random((h, w, 4)).astype(np.float32)
    p2 = rng.random((h, w, 4)).astype(np.float32)
    out = cf.predict_proba_rows(meta, p1, p2, row_chunk=16)
    want = np.zeros((h, w, 4), np.float32)
    X = np.concatenate((p1, p2), axis=-1).reshape(-1, cf.N_CHANNELS)
    p = meta.predict_proba(np.ascontiguousarray(X))
    want[...] = p.reshape(h, w, 4)
    assert out.shape == (h, w, 4)
    assert np.allclose(out, want, atol=1e-6)
    assert np.allclose(out.sum(axis=-1), 1.0, atol=1e-5)


def test_predict_proba_rows_rejects_bad_grids():
    meta = _toy_meta()
    p1 = np.zeros((4, 5, 4), np.float32)
    p2 = np.zeros((4, 6, 4), np.float32)     # different width
    with pytest.raises(ValueError):
        cf.predict_proba_rows(meta, p1, p2)
    p3 = np.zeros((4, 5, 3), np.float32)     # wrong channel count
    with pytest.raises(ValueError):
        cf.predict_proba_rows(meta, p1, p3)


def test_spec_block_roundtrips_through_the_loader(tmp_path, monkeypatch):
    models = _setup_models(tmp_path)
    monkeypatch.setenv("FLACA_MODELS_DIR", models)
    spec = _save_fusion(models)
    assert spec["version"] == cf.FUSION_VERSION
    assert spec["classes"] == list(META_CLASSES)
    assert spec["n_channels"] == cf.N_CHANNELS
    assert spec["channel_names"] == list(cf.CHANNEL_NAMES)
    assert spec["meta"] == cf.meta_spec_block()
    loaded = cf.fusion_load()
    assert loaded is not None
    meta, spec2 = loaded
    assert spec2 == spec
    assert meta.n_features_in_ == cf.N_CHANNELS
    assert cf.status()["available"] is True


def test_loader_rejects_a_retuned_meta_model_file(tmp_path, monkeypatch):
    # review E-20-1 F1: the frozen recipe is verified on the MODEL FILE,
    # not only in spec.json. A differently-configured classifier dumped
    # over model.joblib (spec untouched) must not load.
    models = _setup_models(tmp_path)
    monkeypatch.setenv("FLACA_MODELS_DIR", models)
    _save_fusion(models)
    assert cf.fusion_load() is not None
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(5)
    X = rng.normal(size=(800, cf.N_CHANNELS)).astype(np.float32)
    y = (np.arange(800) % 4).astype(np.int32) + 1
    frozen = {"max_iter": cf.META_MAX_ITER, "C": cf.META_C,
              "class_weight": cf.META_CLASS_WEIGHT,
              "solver": cf.META_SOLVER, "l1_ratio": cf.META_L1_RATIO,
              "random_state": cf.SEED}
    d = os.path.join(models, cf.FUSION_VERSION)
    model_p = os.path.join(d, "model.joblib")

    def _save_bad(**over):
        kw = dict(frozen)
        kw.update(over)
        joblib.dump(LogisticRegression(**kw).fit(X, y), model_p)

    # the reviewer's exact scenario: C=10, no class weight, 300 iters,
    # seed 7 - spec.json still claims the frozen recipe
    _save_bad(C=10.0, class_weight=None, max_iter=300, random_state=7)
    assert cf.fusion_load() is None
    # each frozen attribute is the contract, one at a time
    for over in ({"C": 10.0}, {"class_weight": None}, {"max_iter": 300},
                 {"random_state": 7}, {"solver": "newton-cholesky"},
                 {"solver": "saga", "l1_ratio": 1.0}):
        _save_bad(**over)
        assert cf.fusion_load() is None, over
    # ...and the contract is a LogisticRegression at all: a boosted
    # meta with the same 8 features and 4 classes must not load either
    from sklearn.ensemble import HistGradientBoostingClassifier
    joblib.dump(HistGradientBoostingClassifier(random_state=0).fit(X, y),
                model_p)
    assert cf.fusion_load() is None
    # the frozen recipe loads again once the model file is restored
    _save_fusion(models)
    assert cf.fusion_load() is not None


def test_loader_rejects_a_stale_meta_recipe(tmp_path, monkeypatch):
    # a re-tuned meta (different C, class weight or seed) must not load:
    # the fusion is the fixed recipe, nothing is tuned after the fact
    models = _setup_models(tmp_path)
    monkeypatch.setenv("FLACA_MODELS_DIR", models)
    spec = _save_fusion(models)
    for key, bad in (("C", 10.0), ("class_weight", None), ("seed", 7),
                     ("max_iter", 4000), ("algorithm", "hgb")):
        s = json.loads(json.dumps(spec))
        s["meta"][key] = bad
        _save_fusion(models, spec=s)
        assert cf.fusion_load() is None, key
        assert cf.status()["available"] is False


def test_loader_rejects_version_classes_and_channels(tmp_path, monkeypatch):
    models = _setup_models(tmp_path)
    monkeypatch.setenv("FLACA_MODELS_DIR", models)
    spec = _save_fusion(models)
    for key, bad in (("version", "condition-fusion-v2"),
                     ("classes", [1, 2, 3]),
                     ("n_channels", 4),
                     ("features_version", pf.FEATURES_VERSION + 1)):
        s = json.loads(json.dumps(spec))
        s[key] = bad
        _save_fusion(models, spec=s)
        assert cf.fusion_load() is None, key
    s = json.loads(json.dumps(spec))
    s["channel_names"] = list(reversed(cf.CHANNEL_NAMES))
    _save_fusion(models, spec=s)
    assert cf.fusion_load() is None


def test_loader_rejects_non_object_and_corrupt_files(tmp_path, monkeypatch):
    models = _setup_models(tmp_path)
    monkeypatch.setenv("FLACA_MODELS_DIR", models)
    _save_fusion(models)
    d = os.path.join(models, cf.FUSION_VERSION)
    for content in ("null", "[1, 2]", "7", "not json at all"):
        with open(os.path.join(d, "spec.json"), "w") as f:
            f.write(content)
        assert cf.fusion_load() is None, content
    with open(os.path.join(d, "model.joblib"), "wb") as f:
        f.write(b"corrupt")
    _save_fusion(models)          # restore the model, keep testing below
    os.remove(os.path.join(d, "spec.json"))
    assert cf.fusion_load() is None          # missing spec
    _save_fusion(models)
    os.remove(os.path.join(d, "model.joblib"))
    assert cf.fusion_load() is None          # missing model file


def test_loader_rejects_a_changed_base_model(tmp_path, monkeypatch):
    # THE guard: the on-disk base models must be byte-identical to the
    # pinned digests, or the report falls back instead of fusing
    # something else
    models = _setup_models(tmp_path)
    monkeypatch.setenv("FLACA_MODELS_DIR", models)
    _save_fusion(models)
    assert cf.fusion_load() is not None
    for name, _ in cf.BASES:
        p = os.path.join(models, name, "model.joblib")
        with open(p, "ab") as f:      # one extra byte: a retrained base
            f.write(b"x")
        assert cf.fusion_load() is None, name
        assert cf.status()["reason"].startswith("a pinned base model"), name
        # restore the original file
        with open(p, "wb") as f:
            f.write(b"toy-base-model-bytes")
        assert cf.fusion_load() is not None, name


def test_loader_rejects_a_changed_base_spec(tmp_path, monkeypatch):
    # review E-20-1 F2: the DINO base's PCA mean/components live in its
    # spec.json, not in model.joblib - a changed spec (model file
    # untouched) must be refused, or the fusion would run on channels
    # different from those it was trained on
    models = _setup_models(tmp_path)
    monkeypatch.setenv("FLACA_MODELS_DIR", models)
    _save_fusion(models)
    assert cf.fusion_load() is not None
    for name, _ in cf.BASES:
        p = os.path.join(models, name, "spec.json")
        with open(p, "ab") as f:      # one extra byte: a changed PCA block
            f.write(b"x")
        assert cf.fusion_load() is None, name
        assert cf.status()["reason"].startswith("a pinned base"), name
        # restore the original file
        with open(p, "wb") as f:
            f.write(b'{"version": "toy"}')
        assert cf.fusion_load() is not None, name


def test_loader_rejects_a_missing_base_model(tmp_path, monkeypatch):
    models = _setup_models(tmp_path)
    monkeypatch.setenv("FLACA_MODELS_DIR", models)
    _save_fusion(models)
    p = os.path.join(models, cf.BASES[1][0], "model.joblib")
    os.remove(p)
    assert cf.fusion_load() is None
    assert cf.status()["available"] is False


def test_loader_rejects_a_base_digest_block_of_wrong_shape(tmp_path, monkeypatch):
    models = _setup_models(tmp_path)
    monkeypatch.setenv("FLACA_MODELS_DIR", models)
    spec = _save_fusion(models)
    s = json.loads(json.dumps(spec))
    s["bases"][cf.BASES[0][0]]["model_sha256"] = "zz"      # not 64-hex
    _save_fusion(models, spec=s)
    assert cf.fusion_load() is None
    s = json.loads(json.dumps(spec))
    s["bases"][cf.BASES[0][0]]["spec_sha256"] = "zz"       # not 64-hex
    _save_fusion(models, spec=s)
    assert cf.fusion_load() is None
    s = json.loads(json.dumps(spec))
    del s["bases"][cf.BASES[0][0]]["spec_sha256"]          # missing pin
    _save_fusion(models, spec=s)
    assert cf.fusion_load() is None
    s = json.loads(json.dumps(spec))
    del s["bases"][cf.BASES[1][0]]                          # missing base
    _save_fusion(models, spec=s)
    assert cf.fusion_load() is None


def test_loader_rejects_a_meta_with_the_wrong_channels_or_classes(
        tmp_path, monkeypatch):
    models = _setup_models(tmp_path)
    monkeypatch.setenv("FLACA_MODELS_DIR", models)
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(3)
    wide = LogisticRegression(max_iter=100).fit(
        rng.normal(size=(400, 4)), np.arange(400) % 2 + 1)
    _save_fusion(models, meta=wide)
    assert cf.fusion_load() is None                 # n_features_in_ != 8
    two = LogisticRegression(max_iter=100).fit(
        rng.normal(size=(400, cf.N_CHANNELS)), np.arange(400) % 2 + 1)
    _save_fusion(models, meta=two)
    assert cf.fusion_load() is None                 # classes_ != 1..4


def test_status_reports_the_reason_when_absent(tmp_path, monkeypatch):
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path / "none"))
    st = cf.status()
    assert st["available"] is False
    assert st["reason"].startswith("spec not found")


def test_base_model_sha256_missing_file_is_none(tmp_path, monkeypatch):
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path / "none"))
    assert cf.base_model_sha256("pixel-v1") is None
