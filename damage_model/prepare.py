"""Samples training pixels from the training images and stores their features in damage_model/cache/.

    python -m damage_model.prepare                  # every downloaded dataset
    python -m damage_model.prepare artefact         # one dataset

Already prepared images are skipped, so it can be stopped and resumed. Changing the features, the
sampling or a class mapping in config.py starts a new cache automatically.
"""
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import config
from .config import CACHE_DIR, CLASSES, IGNORE, SAMPLES_PER_CLASS, SEED
from .datasets import available, iter_all
from .features import N_FEATURES, compute_features, resize_labels, to_working_size


def cache_key():
    """Changes whenever anything that affects the sampled data changes."""
    parts = [config.SIGMAS, config.MAX_SIDE, SAMPLES_PER_CLASS, SEED, CLASSES, config.ARTEFACT_MAP,
             sorted(config.ARTEFACT_EXCLUDE_MATERIALS or []), config.MURALDH, N_FEATURES]
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:10]


def cache_dir():
    return CACHE_DIR / cache_key()


def sample_image(meta, rgb, labels):
    """Features and labels of up to SAMPLES_PER_CLASS random pixels of every class in the image."""
    small, _ = to_working_size(rgb)
    lab = resize_labels(labels, (small.shape[1], small.shape[0]))
    flat = lab.ravel()
    rng = np.random.default_rng(int(hashlib.sha256(meta["id"].encode()).hexdigest()[:8], 16) ^ SEED)
    picks = []
    for c in range(len(CLASSES)):
        idx = np.flatnonzero(flat == c)
        if len(idx):
            picks.append(rng.choice(idx, min(len(idx), SAMPLES_PER_CLASS), replace=False))
    if not picks:
        return None
    picks = np.concatenate(picks)
    feats = compute_features(small).reshape(-1, N_FEATURES)
    return feats[picks], flat[picks]


def main(names):
    out = cache_dir()
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({"classes": CLASSES, "datasets": names}, indent=2))
    t0, done, skipped = time.time(), 0, 0

    def work(item):
        meta, rgb, labels = item
        path = out / f"{meta['dataset']}__{meta['id']}.npz"
        res = sample_image(meta, rgb, labels)
        if res is None:
            return meta, 0
        X, y = res
        np.savez(path, X=X, y=y, material=meta["material"], dataset=meta["dataset"])
        return meta, len(y)

    def todo():
        nonlocal skipped
        for meta, rgb, labels in iter_all(names, split="train"):
            if (out / f"{meta['dataset']}__{meta['id']}.npz").exists():
                skipped += 1
                continue
            if not (labels != IGNORE).any():
                continue
            yield meta, rgb, labels

    with ThreadPoolExecutor(4) as pool:
        for meta, n in pool.map(work, todo()):
            done += 1
            print(f"  [{done}] {meta['dataset']}/{meta['id']} ({meta['material']}): {n} pixels "
                  f"({time.time() - t0:.0f} s)", flush=True)
    print(f"Prepared {done} images, {skipped} already done. Cache: {out}")


if __name__ == "__main__":
    names = sys.argv[1:] or available()
    if not names:
        raise SystemExit("No dataset downloaded yet: run  python -m damage_model.download artefact")
    main(names)
