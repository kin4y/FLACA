"""Takes the README screenshots (media/*.jpg) of the running app with Playwright.

    pip install playwright && python -m playwright install chromium
    python tools/make_screenshots.py

The app runs in this process on a free port; the photos come from tests/data and
the 3D model is a procedural vase (vase_obj() below).
"""
import io
import os
import socket
import sys
import tempfile
import threading
import time

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tests")]
os.chdir(ROOT)
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ["FLACA_ENABLE_MESH"] = "1"

import synth  # noqa: E402

OUT = os.path.join(ROOT, "media")
DATA = os.path.join(ROOT, "tests", "data")
VIEWPORT = {"width": 1280, "height": 820}


def serve():
    import uvicorn
    import app as app_module
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app_module.app, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.05)
    return f"http://127.0.0.1:{port}"


def vase_obj(height=30.0, n_around=96, n_up=64):
    """A vase (surface of revolution, in cm) and its painted texture.

    The texture's columns go around the vase and its rows up, so the neck gets as many
    texels as the wide belly: a texel on the neck covers much less surface.
    """
    t = np.linspace(0, 1, n_up + 1)
    radius = 4 + 6 * np.sin(np.pi * (t * 0.9 + 0.05)) ** 1.5 - 2.2 * np.exp(-((t - 0.88) / 0.07) ** 2)
    ang = np.linspace(0, 2 * np.pi, n_around + 1)
    lines = []
    for i, ti in enumerate(t):
        for a in ang:
            lines.append(f"v {radius[i] * np.cos(a):.4f} {ti * height:.4f} {radius[i] * np.sin(a):.4f}")
    for i in range(n_up + 1):
        for j in range(n_around + 1):
            lines.append(f"vt {j / n_around:.5f} {t[i]:.5f}")
    idx = lambda i, j: i * (n_around + 1) + j + 1  # noqa: E731
    for i in range(n_up):
        for j in range(n_around):
            a, b, c, d = idx(i, j), idx(i, j + 1), idx(i + 1, j + 1), idx(i + 1, j)
            lines.append(f"f {a}/{a} {b}/{b} {c}/{c}")
            lines.append(f"f {a}/{a} {c}/{c} {d}/{d}")
    w, h = 1024, 768
    tex = synth.plaster_photo(w, h, seed=11).astype(np.float32)
    rows = np.arange(h)[:, None] / h
    tex[((np.abs(rows - 0.40) < 0.03) | (np.abs(rows - 0.58) < 0.018)).repeat(w, 1)] = (60, 40, 34)
    tex[(np.abs(rows - 0.75) < 0.05).repeat(w, 1)] = (150, 70, 45)
    buf = io.BytesIO()
    Image.fromarray(np.clip(tex, 0, 255).astype(np.uint8)).save(buf, "PNG")
    return "\n".join(lines).encode(), buf.getvalue()


def shot(page, name):
    page.wait_for_timeout(400)
    page.screenshot(path=os.path.join(OUT, name), type="jpeg", quality=84)
    print("wrote media/" + name)


def main():
    from playwright.sync_api import sync_playwright
    base = serve()
    tmp = tempfile.mkdtemp()
    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--enable-unsafe-swiftshader"])
        ctx = browser.new_context(viewport=VIEWPORT, color_scheme="light")
        page = ctx.new_page()

        page.goto(base + "/")
        shot(page, "home.jpg")

        # color analysis: step 2 and the results
        page.goto(base + "/color")
        page.set_input_files("#file", os.path.join(DATA, "sherd_photo.jpg"))
        page.wait_for_url("**/color/check/**")
        page.wait_for_function("document.getElementById('k-suggest').textContent.includes('We found')", timeout=30000)
        shot(page, "color_check.jpg")
        page.click("#btn-good")
        page.wait_for_function("window.flacaResults !== undefined", timeout=30000)
        page.locator("#cluster-list .cluster").nth(1).click()
        shot(page, "results.jpg")
        page.evaluate("window.scrollTo(0, 560)")
        shot(page, "results_charts.jpg")

        # the cutter with an automatic outline
        page.goto(base + "/cut")
        page.set_input_files("#file", os.path.join(DATA, "sherd_photo.jpg"))
        page.wait_for_function("!document.getElementById('btn-auto').disabled", timeout=30000)
        page.click("#btn-auto")
        page.wait_for_function("document.getElementById('status').textContent.includes('outline')", timeout=30000)
        shot(page, "cutter.jpg")

        # the annotator on the real wall painting: the blue paint, saved as a category
        page.goto(base + "/annotate")
        page.set_input_files("#drop-input", os.path.join(DATA, "wall_photo.png"))
        page.wait_for_function("window.flacaAnnotate.S.dist !== null", timeout=30000)
        page.fill("#hex", "#6e96a5")
        page.press("#hex", "Enter")
        page.wait_for_function("window.flacaAnnotate.S.loaded.dist.includes('#6e96a5')", timeout=30000)
        page.evaluate("window.flacaAnnotate.setTolerance(16)")
        page.fill("#cat-name", "Blue paint")
        page.click("#btn-save")
        page.wait_for_function("window.flacaAnnotate.S.order.length === 1", timeout=30000)
        page.wait_for_timeout(5500)  # let the notice fade
        shot(page, "annotator.jpg")

        # 3D: upload the vase, analyze, view
        obj, tex = vase_obj()
        open(os.path.join(tmp, "vase.obj"), "wb").write(obj)
        open(os.path.join(tmp, "vase_texture.png"), "wb").write(tex)
        page.goto(base + "/mesh")
        page.set_input_files("#obj", os.path.join(tmp, "vase.obj"))
        page.set_input_files("#tex", os.path.join(tmp, "vase_texture.png"))
        page.check("input[name=unit][value=cm]")
        shot(page, "mesh_upload.jpg")
        page.click("#btn-upload")
        page.wait_for_url("**/color/check/**", timeout=30000)
        page.wait_for_function("document.getElementById('k-suggest').textContent.includes('We found')", timeout=30000)
        page.fill("#k", "4")
        page.click("#btn-good")
        page.wait_for_function("window.flacaResults !== undefined", timeout=30000)
        page.click("#mesh-view")
        page.wait_for_function("window.flacaMesh && window.flacaMesh.meshes && window.flacaMesh.meshes.length > 0",
                               timeout=30000)
        page.locator("#legend .cluster").nth(2).click()
        page.wait_for_timeout(800)
        shot(page, "mesh_viewer.jpg")

        # one page in the dark theme
        dark = browser.new_context(viewport=VIEWPORT, color_scheme="dark")
        dpage = dark.new_page()
        dpage.goto(page.url.replace("/mesh/view/", "/color/results/"))
        dpage.wait_for_function("window.flacaResults !== undefined", timeout=30000)
        shot(dpage, "results_dark.jpg")
        browser.close()


if __name__ == "__main__":
    main()
