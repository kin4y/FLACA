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
            # SwiftShader: software WebGL for the 3D viewer in headless Chromium
            b = p.chromium.launch(args=["--enable-unsafe-swiftshader"])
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


HERE = os.path.dirname(os.path.abspath(__file__))
CONTRAST_AUDIT = open(os.path.join(HERE, "js", "contrast_audit.js")).read()
# The browser logs failed requests itself; these are expected where a test provokes them
EXPECTED_HTTP = "Failed to load resource: the server responded with a status of"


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


def open_results(page, live_server, k=4):
    upload_and_check(page, live_server, "sherd_photo.jpg")
    page.fill("#k", str(k))
    page.click("#btn-good")
    page.wait_for_url("**/color/results/**", timeout=20000)
    page.wait_for_function("window.flacaResults !== undefined", timeout=15000)


def results_clusters(page):
    return page.evaluate("window.flacaResults.data.clusters.map(c => ({index: c.index, label: c.label, name: c.name, "
                         "percent: c.percent, members: c.members, hidden: c.hidden}))")


def test_results_rename_merge_hide(live_server, page):
    open_results(page, live_server, k=4)
    before = results_clusters(page)
    rows = page.locator("#cluster-list .cluster")
    assert rows.count() == 4

    # rename: double-click the name, type, Enter
    rows.nth(0).locator(".name").dblclick()
    page.keyboard.type("Slip")  # the name is selected when the field opens
    page.keyboard.press("Enter")
    page.wait_for_function("window.flacaResults.data.clusters[0].name === 'Slip'")
    assert rows.nth(0).locator(".name").inner_text() == "Slip"

    # merge: drag the third color onto the second
    rows.nth(2).drag_to(rows.nth(1))
    page.wait_for_function("window.flacaResults.data.clusters.length === 3", timeout=10000)
    after = results_clusters(page)
    merged = next(c for c in after if len(c["members"]) == 2)
    assert merged["members"] == sorted([before[1]["index"], before[2]["index"]])
    assert abs(merged["percent"] - (before[1]["percent"] + before[2]["percent"])) < 1e-9
    assert abs(sum(c["percent"] for c in after) - 100) < 1e-6
    assert page.locator("#cluster-list .cluster").count() == 3
    assert page.locator("#chart-share svg path").count() == 3

    # undo from the message, then merge again with the keyboard: M, then Enter on the target
    page.locator(".toast button", has_text="Undo").click()
    page.wait_for_function("window.flacaResults.data.clusters.length === 4", timeout=10000)
    page.locator("#cluster-list .cluster").nth(3).focus()
    page.keyboard.press("m")
    page.keyboard.press("Shift+Tab")   # the eye button of the same row
    page.keyboard.press("Shift+Tab")   # the row above
    page.keyboard.press("Enter")
    page.wait_for_function("window.flacaResults.data.clusters.length === 3", timeout=10000)
    keyed = next(c for c in results_clusters(page) if len(c["members"]) == 2)
    assert keyed["members"] == sorted([before[2]["index"], before[3]["index"]])

    # hide a color: the views skip it, the numbers stay
    page.locator("#cluster-list .cluster").nth(0).locator(".eye").click()
    page.wait_for_function("window.flacaResults.data.clusters[0].hidden === true")
    assert page.locator("#cluster-list .cluster.hidden-cluster").count() == 1

    # the edits are kept on the server: a reload shows them, and the downloads include them
    page.reload()
    page.wait_for_function("window.flacaResults !== undefined", timeout=15000)
    assert [c["name"] for c in results_clusters(page)][0] == "Slip"
    assert page.locator("#cluster-list .cluster").count() == 3
    aid = page.url.rsplit("/", 1)[1]
    csv = page.request.get(f"{live_server}/api/v1/analyses/{aid}/export.csv").text()
    assert "Slip" in csv and " + " in csv
    assert not page.errors, page.errors


def test_annotator_end_to_end(live_server, page):
    A = "window.flacaAnnotate"
    page.goto(f"{live_server}/annotate")
    page.set_input_files("#drop-input", os.path.join(DATA, "sherd_photo.jpg"))
    page.wait_for_function(f"{A}.S.dist !== null", timeout=20000)

    # eyedropper on the middle of the sherd
    page.click("#btn-pick")
    box = page.locator("#canvas").bounding_box()
    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    assert page.locator("#loupe").is_visible() and page.inner_text("#loupe-hex").startswith("#")
    page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    page.wait_for_function("document.getElementById('hex').value !== '#3498db'", timeout=10000)
    picked = page.input_value("#hex")
    page.wait_for_function(f"{A}.S.loaded.dist && {A}.S.loaded.dist.includes('{picked}')", timeout=10000)
    page.keyboard.press("Escape")

    # the tolerance preview is computed in the browser: no server request while it moves
    requests = []
    page.on("request", lambda r: requests.append(r.url))
    sig = canvas_signature(page, "canvas")
    for v in ("4", "16", "20"):
        page.locator("#tol").fill(v)
    assert requests == [], requests
    assert canvas_signature(page, "canvas") != sig
    stats = page.inner_text("#sel-stats")
    assert "of the image" in stats and "of the object" in stats
    preview_pct = float(stats.split("Selected: ")[1].split(" %")[0])

    # saving selects the same pixels as the preview
    page.fill("#cat-name", "Body")
    page.click("#btn-save")
    page.wait_for_function(f"{A}.S.order.length === 1")
    saved = page.evaluate(f"{A}.S.layers['Body'].total_pct")
    assert abs(saved - preview_pct) < 0.01

    # a second category, undo and redo it
    page.fill("#hex", "#c8c8c4")
    page.press("#hex", "Enter")
    page.wait_for_function(f"{A}.S.loaded.dist.includes('#c8c8c4')", timeout=10000)
    page.fill("#cat-name", "Background")
    page.click("#btn-save")
    page.wait_for_function(f"{A}.S.order.length === 2")
    page.click("#btn-undo")
    page.wait_for_function(f"{A}.S.order.length === 1")
    page.keyboard.press("Control+Shift+z")
    page.wait_for_function(f"{A}.S.order.length === 2")

    # every view draws without errors; the categories view uses the saved masks
    for v in ("photo", "heat", "isolate", "categories", "highlight"):
        page.click(f".segmented [data-view={v}]")
    page.wait_for_function(f"{A}.S.cats !== null")

    # adjustments with a reset per slider
    page.click("#adj-card summary")
    page.locator("#adj-con").fill("1.4")
    page.wait_for_function(f"JSON.parse({A}.S.loaded.adj).con === 1.4", timeout=10000)
    assert page.is_enabled("[data-reset=con]")
    page.click("[data-reset=con]")
    page.wait_for_function(f"JSON.parse({A}.S.loaded.adj).con === 1", timeout=10000)
    assert not page.is_enabled("[data-reset=con]")

    # report preview and the PDF
    page.click("#btn-report")
    page.wait_for_function("document.querySelectorAll('#report-body h3').length === 2", timeout=15000)
    href = page.get_attribute("#report-pdf", "href")
    assert page.request.get(f"{live_server}{href}").body()[:4] == b"%PDF"
    page.click("#report-cancel")

    # save the project and open it again: categories, color and tolerance come back
    with page.expect_download() as dl:
        page.click("#btn-save-project")
    path = dl.value.path()
    old_sid = page.evaluate(f"{A}.S.sid")
    page.locator("#tol").fill("3")
    page.set_input_files("#project-input", path)
    page.wait_for_function(f"{A}.S.sid !== '{old_sid}' && {A}.S.order.length === 2", timeout=20000)
    assert page.input_value("#hex") == "#c8c8c4" and page.input_value("#tol") == "20"
    page.wait_for_function(f"{A}.S.loaded.dist && {A}.S.loaded.dist.includes('#c8c8c4')", timeout=10000)
    assert not page.errors, page.errors


def test_mesh_upload_to_viewer(live_server, page, tmp_path):
    import test_mesh
    obj, tex = tmp_path / "two.obj", tmp_path / "tex.png"
    obj.write_bytes(test_mesh.TWO_SQUARES_OBJ)
    tex.write_bytes(test_mesh._texture_png())
    page.goto(f"{live_server}/mesh")
    page.set_input_files("#obj", str(obj))
    page.set_input_files("#tex", str(tex))
    page.check("input[name=unit][value=cm]")
    page.click("#btn-upload")
    page.wait_for_url("**/color/check/**", timeout=15000)
    assert "texture of your 3D model" in page.inner_text("#outline-msg")
    assert page.locator("#btn-scale").is_hidden()
    page.wait_for_function("document.getElementById('k-suggest').textContent.includes('We found')", timeout=20000)
    page.fill("#k", "2")
    page.click("#btn-good")
    page.wait_for_function("window.flacaResults !== undefined", timeout=20000)
    assert "50.0 % of surface" in page.inner_text("#cluster-list")
    page.select_option("#mesh-unit", "mm")
    page.wait_for_function("window.flacaResults.data.mesh.unit === 'mm'")
    page.click("#mesh-view")
    page.wait_for_url("**/mesh/view/**", timeout=15000)
    page.wait_for_function("window.flacaMesh !== undefined && (!window.flacaMesh.webgl || window.flacaMesh.meshes.length > 0)",
                           timeout=20000)
    legend = page.inner_text("#legend")
    assert legend.count("1.00 mm²") == 2 and legend.count("50.0 % of surface") == 2
    page.locator("#legend .cluster").nth(1).click()
    assert page.evaluate("window.flacaMesh.state.mode") == "highlight"
    assert not page.errors, page.errors


def test_layout_and_contrast(live_server, browser):
    """Every page: no horizontal scrolling at 1280 px or in a narrow window, and WCAG AA text contrast,
    in both themes and both modes."""
    import test_mesh
    ctx = browser.new_context()
    rq = ctx.request
    up = rq.post(f"{live_server}/api/v1/uploads", multipart={"file": {"name": "s.jpg", "mimeType": "image/jpeg",
                                                                     "buffer": open(os.path.join(DATA, "sherd_photo.jpg"), "rb").read()}}).json()
    rq.post(f"{live_server}/api/v1/uploads/{up['id']}/detect", data={})
    aid = rq.post(f"{live_server}/api/v1/analyses", data={"upload_id": up["id"], "params": {"k": 4, "exclude_edge_px": 8}}).json()["id"]
    m = rq.post(f"{live_server}/api/v1/meshes", multipart={
        "unit": "cm", "obj_file": {"name": "a.obj", "mimeType": "text/plain", "buffer": test_mesh.TWO_SQUARES_OBJ},
        "tex_file": {"name": "t.png", "mimeType": "image/png", "buffer": test_mesh._texture_png()}}).json()
    maid = rq.post(f"{live_server}/api/v1/analyses", data={"upload_id": m["id"], "params": {"k": 2}}).json()["id"]
    ctx.close()
    pages = {"/": None, "/color": None, f"/color/check/{up['id']}?detect=0": "check", f"/color/results/{aid}": "results",
             f"/cut?upload={up['id']}": None, "/annotate": None, "/mesh": None, f"/mesh/view/{maid}": "mesh",
             f"/color/results/{maid}": "results", "/no-such-page": None}
    problems = []
    for scheme in ("light", "dark"):
        for advanced in (False, True):
            for width in (1280, 768):
                ctx = browser.new_context(viewport={"width": width, "height": 900}, color_scheme=scheme)
                ctx.add_init_script(f"try {{ localStorage.setItem('flaca-advanced', '{int(advanced)}'); }} catch (e) {{}}")
                pg = ctx.new_page()
                for path, kind in pages.items():
                    pg.goto(f"{live_server}{path}")
                    if kind == "check":
                        pg.wait_for_function("document.getElementById('k-suggest').textContent.includes('We found')", timeout=20000)
                    elif kind == "results":
                        pg.wait_for_function("window.flacaResults !== undefined", timeout=15000)
                    elif kind == "mesh":
                        pg.wait_for_function("window.flacaMesh !== undefined", timeout=20000)
                    where = f"{path} ({scheme}, {'advanced' if advanced else 'easy'}, {width} px)"
                    sw, cw = pg.evaluate("[document.documentElement.scrollWidth, document.documentElement.clientWidth]")
                    if sw > cw + 1:
                        problems.append(f"{where}: scrolls sideways ({sw} > {cw} px)")
                    for bad in pg.evaluate(CONTRAST_AUDIT):
                        problems.append(f"{where}: contrast {bad['ratio']} < {bad['need']} for '{bad['text']}' ({bad['where']})")
                ctx.close()
    assert not problems, "\n".join(problems)


def test_repeat_an_earlier_analysis(live_server, page, tmp_path):
    open_results(page, live_server, k=4)
    first = results_clusters(page)
    aid = page.url.rsplit("/", 1)[1]
    export = tmp_path / "flaca_export.json"
    export.write_bytes(page.request.get(f"{live_server}/api/v1/analyses/{aid}/export.json").body())
    page.evaluate("localStorage.setItem('flaca-advanced', '1')")
    upload_and_check(page, live_server, "sherd_photo.jpg")
    assert page.locator("#btn-repeat").is_visible()
    page.set_input_files("#repeat-file", str(export))
    page.wait_for_url("**/color/results/**", timeout=20000)
    page.wait_for_function("window.flacaResults !== undefined", timeout=15000)
    assert page.url.rsplit("/", 1)[1] != aid
    assert results_clusters(page) == first
    assert "earlier analysis" in page.inner_text("#area-list")
    assert not page.errors, page.errors
