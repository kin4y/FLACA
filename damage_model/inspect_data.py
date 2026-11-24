"""Shows what a dataset contains, to check or set up its class mapping.

    python -m damage_model.inspect_data artefact
    python -m damage_model.inspect_data muraldh
"""
import sys
from collections import Counter

import numpy as np
from PIL import Image

from .config import ARTEFACT_EXCLUDE_MATERIALS, ARTEFACT_MAP, ARTEFACT_RAW, DATA_DIR
from .datasets import IMAGE_EXTS, artefact_meta

Image.MAX_IMAGE_PIXELS = None


def artefact():
    rows = artefact_meta()
    print(f"{len(rows)} images; excluded materials: {sorted(ARTEFACT_EXCLUDE_MATERIALS or [])}\n")
    print("Images per material (used / all):")
    for mat, n in Counter(r["material"] for r in rows).most_common():
        used = sum(1 for r in rows if r["material"] == mat and r["used"])
        print(f"  {mat:22s} {used:4d} / {n}")
    print("\nRaw classes -> our classes:")
    for v, name in ARTEFACT_RAW.items():
        print(f"  {v:3d} {name:14s} -> {ARTEFACT_MAP.get(name, 'ignored')}")


def muraldh():
    root = DATA_DIR / "muraldh"
    if not root.exists():
        raise SystemExit(f"{root} does not exist: run  python -m damage_model.download muraldh")
    print("Folders (number of image files):")
    counts = Counter(p.parent.relative_to(root) for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    for folder, n in sorted(counts.items()):
        print(f"  {str(folder):60s} {n}")
    print("\nOther files:")
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() not in IMAGE_EXTS:
            print(f"  {p.relative_to(root)}")
    print("\nFolders whose files look like masks (few distinct values):")
    for folder in sorted(counts):
        files = sorted(p for p in (root / folder).iterdir() if p.suffix.lower() in IMAGE_EXTS)[:5]
        values = Counter()
        for f in files:
            img = Image.open(f)
            a = np.asarray(img)
            if a.ndim == 2 or img.mode in ("L", "P", "1"):
                values.update(np.unique(a).tolist())
            else:
                cols, n = np.unique(a.reshape(-1, a.shape[-1])[:, :3], axis=0, return_counts=True)
                if len(cols) <= 32:
                    values.update({tuple(int(x) for x in c): int(k) for c, k in zip(cols, n)})
                else:
                    values = None
                    break
        if values:
            print(f"  {folder}  ({Image.open(files[0]).mode}, e.g. {files[0].name}): {sorted(values)[:32]}")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else ""
    {"artefact": artefact, "muraldh": muraldh}.get(which, lambda: print(__doc__))()
