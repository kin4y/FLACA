"""Runs a trained model on your own photos.

    python -m damage_model.predict photo1.jpg photo2.jpg --name condition_v1 --out results/

For each photo writes <photo>_condition.png (class map), <photo>_overlay.jpg (damage tinted on the
photo) and <photo>_condition.json (share of each class).
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .config import CLASSES
from .model import classify, colorize, load, overlay

Image.MAX_IMAGE_PIXELS = None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+")
    ap.add_argument("--name", default="condition_v1")
    ap.add_argument("--out", default=None, help="output folder (default: next to each photo)")
    args = ap.parse_args()

    forest, _ = load(args.name)
    for p in map(Path, args.images):
        rgb = np.asarray(ImageOps.exif_transpose(Image.open(p)).convert("RGB"))
        labels, small = classify(forest, rgb)
        out = Path(args.out) if args.out else p.parent
        out.mkdir(parents=True, exist_ok=True)
        Image.fromarray(colorize(labels)).save(out / f"{p.stem}_condition.png")
        Image.fromarray(overlay(small, labels)).save(out / f"{p.stem}_overlay.jpg", quality=90)
        shares = {c: round(float((labels == i).mean() * 100), 2) for i, c in enumerate(CLASSES)}
        (out / f"{p.stem}_condition.json").write_text(json.dumps({"model": args.name, "percent": shares}, indent=2))
        print(f"{p.name}: " + ", ".join(f"{c} {v:.1f} %" for c, v in shares.items()))


if __name__ == "__main__":
    main()
