import io
import os
import sys

import numpy as np
import pytest
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (ROOT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("MPLBACKEND", "Agg")
# The tests cover every tool, whatever the deployment switched off (the Docker image hides the 3D tool)
os.environ["FLACA_ENABLE_MESH"] = "1"
# The app resolves its runtime folders relative to the working directory
os.chdir(ROOT)

DATA_DIR = os.path.join(HERE, "data")


def png_bytes(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def data_bytes(name):
    with open(os.path.join(DATA_DIR, name), "rb") as f:
        return f.read()


@pytest.fixture(scope="session")
def app_module():
    import app as app_module
    return app_module


@pytest.fixture()
def client(app_module):
    from fastapi.testclient import TestClient
    with TestClient(app_module.app) as c:
        yield c


@pytest.fixture(scope="session")
def small_photo_png():
    """A small photo-like RGB image (the golden sherd photo, downscaled)."""
    with Image.open(os.path.join(DATA_DIR, "sherd_photo.jpg")) as im:
        arr = np.array(im.convert("RGB").resize((240, 180), Image.BILINEAR))
    return png_bytes(arr)
