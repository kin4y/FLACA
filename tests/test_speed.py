"""Phase 2 speed targets and caching."""
import io
import threading
import time

import numpy as np
from PIL import Image

from conftest import png_bytes

ADJS = {"bri": 1.0, "con": 1.0, "sat": 1.0, "hue": 0, "gam": 1.0, "sha": 1.0, "blu": 0, "tem": 0, "tin": 0,
        "den": 0}


def _photo_1000px():
    import synth
    rgb, _ = synth.sherd_photo(1000, 750, seed=4)
    return png_bytes(rgb)


def _server_ms(r):
    # "process;dur=12.3"
    return float(r.headers["server-timing"].split("dur=")[1])


def test_annotator_server_time_targets(client):
    sid = client.post("/annotator/upload", files={"file": ("p.png", _photo_1000px(), "image/png")}).json()["sid"]
    base = {"sid": sid, "hex": "#a0623e", "thr": 10, "light": False, "wl": 1, "wa": 1, "wb": 1, "adjs": ADJS}
    client.post("/annotator/process", json=base)  # warm up
    tol = [_server_ms(client.post("/annotator/process", json=dict(base, thr=10 + i))) for i in range(5)]
    col = [_server_ms(client.post("/annotator/process", json=dict(base, hex=f"#a0{60 + i:02x}3e"))) for i in range(5)]
    adj = [_server_ms(client.post("/annotator/process", json=dict(base, adjs=dict(ADJS, bri=1.0 + 0.1 * (i + 1)))))
           for i in range(5)]
    assert np.median(tol) < 150, tol
    assert np.median(col) < 150, col
    assert np.median(adj) < 400, adj
    # denoise is computed once and reused while other sliders move
    client.post("/annotator/process", json=dict(base, adjs=dict(ADJS, den=4)))
    after = _server_ms(client.post("/annotator/process", json=dict(base, adjs=dict(ADJS, den=4, bri=1.3))))
    assert after < 400, after


def test_same_image_and_params_hit_the_cache(client, small_photo_png):
    from flaca import pipeline
    pipeline._RESULTS.clear()  # the caches are process-wide; other tests used this image too
    pipeline._PREPARED.clear()

    def run(k):
        r = client.post("/color_analyze", files={"ref_image": ("p.png", small_photo_png, "image/png")},
                        data={"k": str(k)}, follow_redirects=False)
        sid = r.headers["location"].rsplit("/", 1)[1]
        return client.get(f"/api/v1/analyses/{sid}").json()
    first, second, other = run(4), run(4), run(3)
    assert second["cached"] is True and other["cached"] is False
    assert [c["percent"] for c in first["clusters"]] == [c["percent"] for c in second["clusters"]]
    assert len(other["clusters"]) == 3


def test_analysis_api(client, small_photo_png):
    r = client.post("/color_analyze", files={"ref_image": ("p.png", small_photo_png, "image/png")},
                    data={"k": "3"}, follow_redirects=False)
    sid = r.headers["location"].rsplit("/", 1)[1]
    data = client.get(f"/api/v1/analyses/{sid}").json()
    assert len(data["clusters"]) == 3 and abs(sum(c["percent"] for c in data["clusters"]) - 100) < 1e-6
    assert data["bins"]["shown"] == len(data["bins"]["a"]) > 0
    photo = Image.open(io.BytesIO(client.get(data["preview"]["photo_url"]).content))
    labels = np.array(Image.open(io.BytesIO(client.get(data["preview"]["labels_url"]).content)))
    assert photo.size == labels.shape[::-1] == (data["preview"]["width"], data["preview"]["height"])
    assert set(np.unique(labels)) <= {0, 1, 2, 255}
    for name in ("panels", "pie", "bins"):
        png = client.get(f"/api/v1/analyses/{sid}/charts/{name}.png")
        assert png.status_code == 200 and png.content[:4] == b"\x89PNG"
    assert client.get(f"/api/v1/analyses/{sid}/charts/nope.png").status_code == 404
    gone = client.get("/api/v1/analyses/does-not-exist")
    assert gone.status_code == 410 and gone.json()["error"] == "session_expired"


def test_heavy_work_does_not_block_other_requests(client):
    """CPU-heavy endpoints run in the threadpool: a page load is not stuck behind an analysis."""
    import synth
    big, _ = synth.sherd_photo(4000, 3000, seed=8)
    data = png_bytes(big)
    done = []

    def analyze():
        client.post("/color_analyze", files={"ref_image": ("big.png", data, "image/png")}, data={"k": "6"},
                    follow_redirects=False)
        done.append(time.perf_counter())

    t = threading.Thread(target=analyze)
    t.start()
    time.sleep(0.1)  # the analysis is now running
    t0 = time.perf_counter()
    assert client.get("/").status_code == 200
    home_done = time.perf_counter()
    t.join()
    assert done, "analysis did not finish"
    # The page load returned while the analysis was still computing, and quickly
    assert home_done < done[0], "the page load waited for the analysis"
    assert (home_done - t0) * 1000 < 300
