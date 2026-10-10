import os

from flaca.params import DEFAULTS

STATIC_DIR = "static_results"
TEMP_DIR = "temp_uploads"

os.makedirs(STATIC_DIR, exist_ok=True)
os.makedirs(TEMP_DIR, exist_ok=True)

# Defaults of the color analysis form; the single source is flaca/params.py
color_defaults = DEFAULTS.to_dict()
