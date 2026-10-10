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


def canvas_signature(page):
    return page.evaluate("""() => {
        const c = document.getElementById('view-canvas');
        const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
        let s = 0; for (let i = 0; i < d.length; i += 97) s = (s * 31 + d[i]) % 1000000007;
        return s; }""")


def test_results_page_draws_views_without_server_calls(live_server, page):
    page.goto(f"{live_server}/color_analysis")
    page.set_input_files("input[name=ref_image]", os.path.join(DATA, "sherd_photo.jpg"))
    page.fill("input[name=k]", "4")
    page.click("input[type=submit]")
    page.wait_for_url("**/color_results/**")
    page.wait_for_function("window.flacaResults !== undefined", timeout=15000)
    assert page.locator(".bucket-btn").count() == 4
    assert page.locator("#chart-ab svg rect").count() > 50
    assert page.locator("#chart-share svg path").count() == 4

    sig0 = canvas_signature(page)
    requests = []
    page.on("request", lambda r: requests.append(r.url))
    t0 = time.perf_counter()
    page.locator(".bucket-btn").nth(2).click()
    page.wait_for_function("window.flacaResults.state.selected === 2")
    switch_ms = (time.perf_counter() - t0) * 1000
    sig1 = canvas_signature(page)
    for mode in ("isolate", "outline", "map", "original", "highlight"):
        page.click(f"[data-view={mode}]")
    assert sig1 != sig0
    assert requests == [], f"switching views called the server: {requests}"
    assert switch_ms < 500
    assert not page.errors, page.errors


def test_label_map_decodes_exactly(live_server, page):
    """The browser must read the label PNG back without color management changing values."""
    page.goto(f"{live_server}/color_analysis")
    page.set_input_files("input[name=ref_image]", os.path.join(DATA, "wall_cut_alpha.png"))
    page.click("input[type=submit]")
    page.wait_for_function("window.flacaResults !== undefined", timeout=15000)
    values = page.evaluate("""() => { const d = window.flacaResults.view.labels.data; const s = new Set();
        for (let i = 0; i < d.length; i++) s.add(d[i]); return [...s].sort((a, b) => a - b); }""")
    k = page.locator(".bucket-btn").count()
    assert values == list(range(k)) + [255]
