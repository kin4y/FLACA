"""Reads the datasets as (meta, rgb, labels): labels hold indices into CLASSES, or IGNORE."""
import hashlib
import io
from pathlib import Path

import numpy as np
from PIL import Image

from .config import (ANY_DAMAGE, ARTEFACT_EXCLUDE_MATERIALS, ARTEFACT_MAP, ARTEFACT_RAW, CLASSES, DATA_DIR,
                     IGNORE, MURALDH, SEED, TEST_FRACTION)

Image.MAX_IMAGE_PIXELS = None  # some ARTeFACT scans are very large

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def split_of(dataset, image_id):
    """'train' or 'test', fixed per image (does not change when datasets are added)."""
    h = int(hashlib.sha256(f"{SEED}:{dataset}:{image_id}".encode()).hexdigest()[:8], 16)
    return "test" if h / 0xFFFFFFFF < TEST_FRACTION else "train"


def _target(name):
    """Label value of one of our classes, or ANY_DAMAGE for "any damage"."""
    return ANY_DAMAGE if name == "any damage" else CLASSES.index(name)


def _lut(raw_names, mapping):
    """256-entry lookup table: raw mask value -> our label value (IGNORE if unmapped)."""
    lut = np.full(256, IGNORE, np.uint8)
    for value, raw_name in raw_names.items():
        target = mapping.get(raw_name)
        if target is not None:
            lut[value] = _target(target)
    return lut


def _open_rgb(src):
    img = Image.open(io.BytesIO(src) if isinstance(src, bytes) else src)
    return np.asarray(img.convert("RGB"))


# ---------------------------------------------------------------- ARTeFACT

def artefact_files():
    files = sorted((DATA_DIR / "artefact" / "data").glob("train-*.parquet"))
    if not files:
        raise SystemExit("ARTeFACT is not downloaded: run  python -m damage_model.download artefact")
    return files


def artefact_meta():
    """Metadata of every ARTeFACT image (no pixels), with its split and whether it is used."""
    import pyarrow.parquet as pq
    rows = []
    for f in artefact_files():
        t = pq.read_table(f, columns=["id", "material", "content", "type"])
        for r in t.to_pylist():
            used = r["material"] not in (ARTEFACT_EXCLUDE_MATERIALS or set())
            rows.append({**r, "dataset": "artefact", "split": split_of("artefact", r["id"]), "used": used})
    return rows


def iter_artefact(split=None, ids=None):
    """Yields (meta, rgb, labels) for the used ARTeFACT images, optionally one split or a set of ids."""
    import pyarrow.parquet as pq
    lut = _lut(ARTEFACT_RAW, ARTEFACT_MAP)
    for f in artefact_files():
        pf = pq.ParquetFile(f)
        for batch in pf.iter_batches(batch_size=1, columns=["id", "image", "annotation", "material", "content"]):
            r = batch.to_pylist()[0]
            if r["material"] in (ARTEFACT_EXCLUDE_MATERIALS or set()):
                continue
            meta = {"id": r["id"], "dataset": "artefact", "material": r["material"], "content": r["content"],
                    "split": split_of("artefact", r["id"])}
            if (split and meta["split"] != split) or (ids is not None and r["id"] not in ids):
                continue
            rgb = _open_rgb(r["image"]["bytes"])
            ann = np.asarray(Image.open(io.BytesIO(r["annotation"]["bytes"])))
            if ann.ndim == 3:
                ann = ann[..., 0]
            if ann.shape != rgb.shape[:2]:
                ann = np.asarray(Image.fromarray(ann).resize((rgb.shape[1], rgb.shape[0]), Image.NEAREST))
            yield meta, rgb, lut[ann]


# ---------------------------------------------------------------- MuralDH

def muraldh_pairs(split=None):
    """(split, image path, mask path) for the MuralDH images, using the dataset's own train/test split."""
    root = DATA_DIR / "muraldh"
    out = []
    for sp, (img_dir, mask_dir) in MURALDH["splits"].items():
        if split and sp != split:
            continue
        imgs = {p.stem: p for p in (root / img_dir).rglob("*") if p.suffix.lower() in IMAGE_EXTS}
        masks = {p.stem: p for p in (root / mask_dir).rglob("*") if p.suffix.lower() in IMAGE_EXTS}
        out += [(sp, imgs[k], masks[k]) for k in sorted(imgs.keys() & masks.keys())]
    if not out and not split:
        raise SystemExit(f"No MuralDH images found in {root}: see MURALDH in damage_model/config.py")
    return out


def _muraldh_labels(mask_path):
    m = np.asarray(Image.open(mask_path))
    if MURALDH["mode"] == "index":
        if m.ndim == 3:
            m = m[..., 0]
        return _lut(MURALDH["raw"], MURALDH["map"])[m]
    rgb = np.asarray(Image.open(mask_path).convert("RGB"))
    out = np.full(rgb.shape[:2], IGNORE, np.uint8)
    for color, raw_name in MURALDH["raw"].items():
        target = MURALDH["map"].get(raw_name)
        if target is not None:
            out[np.all(rgb == np.array(color, np.uint8), axis=-1)] = _target(target)
    return out


def _muraldh_meta(split, img):
    return {"id": img.stem, "dataset": "muraldh", "material": "Mural (Dunhuang)", "content": "", "split": split}


def muraldh_meta():
    return [{**_muraldh_meta(sp, img), "used": True} for sp, img, _ in muraldh_pairs()]


def iter_muraldh(split=None, ids=None):
    for sp, img, mask in muraldh_pairs(split):
        if ids is not None and img.stem not in ids:
            continue
        rgb = _open_rgb(img)
        labels = _muraldh_labels(mask)
        if labels.shape != rgb.shape[:2]:
            labels = np.asarray(Image.fromarray(labels).resize((rgb.shape[1], rgb.shape[0]), Image.NEAREST))
        yield _muraldh_meta(sp, img), rgb, labels


# ---------------------------------------------------------------- all

READERS = {"artefact": (artefact_meta, iter_artefact), "muraldh": (muraldh_meta, iter_muraldh)}


def available():
    """Datasets that are downloaded (and configured)."""
    out = []
    if list((DATA_DIR / "artefact" / "data").glob("train-*.parquet")):
        out.append("artefact")
    if (DATA_DIR / "muraldh").exists():
        out.append("muraldh")
    return out


def iter_all(names, split=None):
    for name in names:
        yield from READERS[name][1](split=split)
