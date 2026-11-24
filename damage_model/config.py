"""Classes, dataset mappings and settings of the condition model.

The model labels every pixel with one condition class. The two public datasets use their own
damage classes; the maps below translate them. A raw class mapped to IGNORE is not used for
training or scoring (e.g. damage types that only occur on photographs or paper).
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"          # downloaded datasets (gitignored)
CACHE_DIR = ROOT / "cache"        # sampled training pixels (gitignored)
MODELS_DIR = ROOT / "models"      # trained models and reports (gitignored)

# ---------------------------------------------------------------- our condition classes
# Binary: what we need is how much of each color is intact. Murals are assumed to be cleaned, so stains and dirt
# that remain count as damage too.
CLASSES = ["intact", "damaged"]
COLORS = {  # for overlays and class maps
    "intact": (0, 0, 0),
    "damaged": (255, 200, 0),
}
IGNORE = 255

# ---------------------------------------------------------------- ARTeFACT (danielaivanova/damaged-media)
# Mask values: 0 = clean, 1..15 = damage classes below, 255 = background (not part of the object).
ARTEFACT_RAW = {
    0: "Clean", 1: "Material loss", 2: "Peel", 3: "Dust", 4: "Scratch", 5: "Hair", 6: "Dirt", 7: "Fold",
    8: "Writing", 9: "Cracks", 10: "Staining", 11: "Stamp", 12: "Sticker", 13: "Puncture", 14: "Burn marks",
    15: "Lightleak", 255: "Background",
}
ARTEFACT_MAP = {
    "Clean": "intact",
    "Material loss": "damaged", "Peel": "damaged", "Puncture": "damaged",
    "Cracks": "damaged", "Scratch": "damaged", "Fold": "damaged",
    "Staining": "damaged", "Dirt": "damaged", "Burn marks": "damaged",
    # everything else (Dust, Hair, Writing, Stamp, Sticker, Lightleak, Background) is ignored
}
# Materials to train on. Photographic negatives and glass plates look nothing like walls; set to None for all.
ARTEFACT_EXCLUDE_MATERIALS = {"Film emulsion", "Glass"}

# ---------------------------------------------------------------- MuralDH (Dryad doi:10.5061/dryad.bnzs7h4jd)
# Download MuralDH.zip in a browser from https://datadryad.org/dataset/doi:10.5061/dryad.bnzs7h4jd and unzip it
# into data/muraldh/. Its segmentation part (Mural_seg/) has 512x512 crops of Dunhuang murals with binary masks
# (0 = intact, 255 = damaged; mostly small paint losses and scratches), already split into train and test.
# Its masks do not say which kind of damage; with our binary classes that does not matter. (With several damage
# classes, map "damaged" to "any damage": such pixels become ANY_DAMAGE, see unet.py.)
MURALDH = {
    "splits": {"train": ("Mural_seg/train/images", "Mural_seg/train/labels"),
               "test": ("Mural_seg/test/images", "Mural_seg/test/labels")},
    "mode": "index",       # "index": mask pixel value = raw class; "rgb": mask color = raw class
    "raw": {0: "intact", 255: "damaged"},
    "map": {"intact": "intact", "damaged": "damaged"},
}
ANY_DAMAGE = 254           # label value: damaged, kind unknown

# ---------------------------------------------------------------- features and training
MAX_SIDE = 1024            # images are scaled so their longer side is at most this, for training and prediction
SIGMAS = (0.7, 1.0, 1.6, 3.5, 5.0, 10.0)   # ilastik's default feature scales
SAMPLES_PER_CLASS = 2000   # training pixels drawn per class and image
TEST_FRACTION = 0.2        # share of images held out for evaluation (fixed split by image id)
SEED = 0
FOREST = dict(n_estimators=100, max_depth=24, min_samples_leaf=3, max_features="sqrt",
              class_weight="balanced_subsample", n_jobs=-1, random_state=SEED)
