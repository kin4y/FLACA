"""Browser tests (Playwright + Chromium). Skipped when Playwright is not installed.

    pip install playwright && python -m playwright install chromium
"""
import os
import socket
import threading
import time

import pytest

playwright = pytest.importorskip("playwright.sync_api")

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


@pytest.fixture(scope="module")
def live_server(app_module):
    import uvicorn
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app_module.app, host="127.0.0.1", port=port, log_level="warning"))
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    t.join(5)


@pytest.fixture(scope="module")
def browser():
    with playwright.sync_playwright() as p:
        try:
            b = p.chromium.launch()
        except Exception as e:  # browsers not downloaded
            pytest.skip(f"Chromium not available: {e}")
        yield b
        b.close()


@pytest.fixture()
def page(browser):
    ctx = browser.new_context(viewport={"width": 1280, "height": 900})
    pg = ctx.new_page()
    pg.errors = []
    pg.on("pageerror", lambda e: pg.errors.append(str(e)))
    pg.on("console", lambda m: pg.errors.append(m.text) if m.type == "error" else None)
    yield pg
    ctx.close()


def canvas_signature(page, canvas_id="view-canvas"):
    return page.evaluate("""(id) => {
        const c = document.getElementById(id);
        const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
        let s = 0; for (let i = 0; i < d.length; i += 97) s = (s * 31 + d[i]) % 1000000007;
        return s; }""", canvas_id)


def upload_and_check(page, live_server, name):
    page.goto(f"{live_server}/color")
    page.set_input_files("#file", os.path.join(DATA, name))
    page.wait_for_url("**/color/check/**", timeout=15000)
    page.wait_for_function("document.getElementById('k-suggest').textContent.includes('We found')", timeout=20000)


def test_color_flow_end_to_end(live_server, page):
    upload_and_check(page, live_server, "sherd_photo.jpg")
    assert "Object found" in page.inner_text("#outline-msg")
    assert page.locator("#confidence").inner_text().startswith("Outline")
    page.fill("#k", "4")
    page.click("#btn-good")
    page.wait_for_url("**/color/results/**", timeout=20000)
    page.wait_for_function("window.flacaResults !== undefined", timeout=15000)
    assert page.locator("#cluster-list .cluster").count() == 4
    assert page.locator("#chart-ab svg rect").count() > 50
    assert page.locator("#chart-share svg path").count() == 4
    assert not page.locator("#shape-card").is_hidden()

    sig0 = canvas_signature(page)
    requests = []
    page.on("request", lambda r: requests.append(r.url))
    t0 = time.perf_counter()
    page.locator("#cluster-list .cluster").nth(2).click()
    page.wait_for_function("window.flacaResults.state.selected === 2")
    switch_ms = (time.perf_counter() - t0) * 1000
    for mode in ("isolate", "outline", "map", "original", "highlight"):
        page.click(f"[data-view={mode}]")
    assert canvas_signature(page) != sig0
    assert requests == [], f"switching views called the server: {requests}"
    assert switch_ms < 500
    assert not page.errors, page.errors


def test_label_map_decodes_exactly(live_server, page):
    """The browser must read the label PNG back without color management changing values."""
    upload_and_check(page, live_server, "wall_cut_alpha.png")
    assert "already cut out" in page.inner_text("#outline-msg")
    page.click("#btn-good")
    page.wait_for_function("window.flacaResults !== undefined", timeout=20000)
    values = page.evaluate("""() => { const d = window.flacaResults.view.labels.data; const s = new Set();
        for (let i = 0; i < d.length; i++) s.add(d[i]); return [...s].sort((a, b) => a - b); }""")
    k = page.locator("#cluster-list .cluster").count()
    assert values == list(range(k)) + [255]
    assert not page.errors, page.errors


def test_excluded_areas_are_hatched(live_server, page):
    upload_and_check(page, live_server, "sherd_photo.jpg")
    page.check("#edge-on")
    assert "differ from the plain method" in page.inner_text("#changes-warning")
    page.click("#btn-good")
    page.wait_for_function("window.flacaResults !== undefined", timeout=20000)
    assert not page.locator("#excluded-legend").is_hidden()
    assert "edge ring" in page.inner_text("#area-list")
    assert not page.errors, page.errors


def test_cutter_detect_edit_and_handoff(live_server, page):
    page.goto(f"{live_server}/cut")
    page.set_input_files("#file", os.path.join(DATA, "sherd_photo.jpg"))
    page.wait_for_function("!document.getElementById('btn-auto').disabled", timeout=15000)
    page.click("#btn-auto")
    page.wait_for_function("document.getElementById('status').textContent.includes('1 outline')", timeout=15000)
    # screen position of the first vertex of the detected outline
    first = page.evaluate("""() => { const ed = window.flacaCutter.editor, p = ed.polys[0].pts[0];
        const r = ed.canvas.getBoundingClientRect();
        return { x: r.left + (p[0] * ed.scale + ed.ox) / ed.dpr, y: r.top + (p[1] * ed.scale + ed.oy) / ed.dpr, wx: p[0], wy: p[1] }; }""")
    page.mouse.move(first["x"], first["y"])
    page.mouse.down()
    page.mouse.move(first["x"] + 25, first["y"] + 15, steps=5)
    page.mouse.up()
    moved = page.evaluate("() => window.flacaCutter.editor.polys[0].pts[0]")
    assert moved[0] > first["wx"] + 5 and moved[1] > first["wy"] + 3
    page.keyboard.press("Control+z")
    back = page.evaluate("() => window.flacaCutter.editor.polys[0].pts[0]")
    assert abs(back[0] - first["wx"]) < 1e-6 and abs(back[1] - first["wy"]) < 1e-6
    page.keyboard.press("Control+Shift+z")
    assert page.evaluate("() => window.flacaCutter.editor.polys[0].pts[0]") == moved
    # right-click deletes a point
    n = page.evaluate("() => window.flacaCutter.editor.polys[0].pts.length")
    page.mouse.click(first["x"] + 25, first["y"] + 15, button="right")
    assert page.evaluate("() => window.flacaCutter.editor.polys[0].pts.length") == n - 1
    page.click("#btn-analyze")
    page.wait_for_url("**/color/check/**", timeout=15000)
    page.wait_for_function("document.getElementById('outline-msg').textContent.includes('Your own outline')", timeout=15000)
    assert not page.errors, page.errors
