"""Trains the condition model (random forest on ilastik-style features) from the prepared pixels.

    python -m damage_model.train                         # model "condition_v1" from everything prepared
    python -m damage_model.train --name walls --materials "Lime plaster" "Mural (Dunhuang)"
"""
import argparse
import json
import time
from collections import Counter

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from .config import CLASSES, FOREST
from .features import feature_names
from .model import model_dir
from .prepare import cache_dir, cache_key


def load_cache(materials=None):
    files = sorted(cache_dir().glob("*.npz"))
    if not files:
        raise SystemExit(f"Nothing prepared in {cache_dir()}: run  python -m damage_model.prepare")
    Xs, ys, mats = [], [], []
    for f in files:
        d = np.load(f)
        mat = str(d["material"])
        if materials and mat not in materials:
            continue
        Xs.append(d["X"]); ys.append(d["y"]); mats.append(np.full(len(d["y"]), mat, dtype=object))
    if not Xs:
        raise SystemExit(f"No prepared images of the materials {materials}")
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(mats), len(Xs)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="condition_v1")
    ap.add_argument("--materials", nargs="*", help="train only on these materials (see inspect_data)")
    ap.add_argument("--no-material-balance", action="store_true",
                    help="let materials with many images (paper) weigh more")
    args = ap.parse_args()

    t0 = time.time()
    X, y, mats, n_images = load_cache(args.materials)
    print(f"{len(y):,} pixels from {n_images} images, {X.shape[1]} features")
    for c, n in sorted(Counter(y.tolist()).items()):
        print(f"  {CLASSES[c]:7s} {n:9,}")

    # every material weighs the same in total, so 187 paper scans do not drown out 23 frescoes
    weights = np.ones(len(y))
    if not args.no_material_balance:
        counts = Counter(mats.tolist())
        weights = np.array([len(y) / (len(counts) * counts[m]) for m in mats])
        print("Material weights: " + ", ".join(f"{m} {len(y) / (len(counts) * n):.2f}"
                                                for m, n in counts.most_common()))

    forest = RandomForestClassifier(**FOREST)
    forest.fit(X, y, sample_weight=weights)
    print(f"Trained in {time.time() - t0:.0f} s")

    out = model_dir(args.name)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(forest, out / "forest.joblib", compress=3)
    importances = sorted(zip(feature_names(), forest.feature_importances_), key=lambda t: -t[1])
    (out / "model.json").write_text(json.dumps({
        "name": args.name, "classes": CLASSES, "cache": cache_key(), "pixels": int(len(y)), "images": n_images,
        "materials": dict(Counter(mats.tolist())), "material_balance": not args.no_material_balance,
        "forest": {k: v for k, v in FOREST.items() if k != "n_jobs"},
        "top_features": [[n, round(float(v), 4)] for n, v in importances[:15]],
        "trained": time.strftime("%Y-%m-%d %H:%M"),
    }, indent=2))
    size = (out / "forest.joblib").stat().st_size / 1e6
    print(f"Saved to {out} ({size:.0f} MB). Next:  python -m damage_model.evaluate --name {args.name}")


if __name__ == "__main__":
    main()
