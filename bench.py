"""Benchmark: times one large photo through the color analysis, stage by stage.

    python bench.py                 # default: 12 MP photo, per-stage breakdown
    python bench.py --mp 24         # another size
    python bench.py --http          # end to end through the web app: upload -> results page
    python bench.py --legacy        # the pre-v2 engine (tests/legacy_engine.py), for comparison
                                    # (the pre-v2 HTTP number, 17.8 s, is in the README)

The test photo is generated once (procedurally, fixed seed) and cached in
.bench_cache/. Peak memory is the process's maximum resident set size.
"""
import argparse
import os
import resource
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(ROOT, ".bench_cache")
os.environ.setdefault("MPLBACKEND", "Agg")


def _make_image(path, w, h):
    from PIL import Image
    sys.path.insert(0, os.path.join(ROOT, "tests"))
    import synth
    rgb, _ = synth.sherd_photo(w, h, seed=21)
    Image.fromarray(rgb).save(path, quality=92)


def bench_image(mp):
    """Path of a cached procedural sherd photo of about `mp` megapixels (4:3, JPEG q92)."""
    w = int(round((mp * 1e6 * 4 / 3) ** 0.5))
    h = int(round(w * 3 / 4))
    path = os.path.join(CACHE, f"sherd_{w}x{h}.jpg")
    if not os.path.exists(path):
        # in a child process: generating the photo needs more memory than analyzing it,
        # and would otherwise count in this process's peak memory
        import multiprocessing
        os.makedirs(CACHE, exist_ok=True)
        p = multiprocessing.get_context("spawn").Process(target=_make_image, args=(path, w, h))
        p.start()
        p.join()
    return path


def peak_rss_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e6 if sys.platform == "darwin" else r / 1e3


class Timer:
    """Collects stage durations; a stage entered twice is added up."""

    def __init__(self):
        self.stages = {}

    def __call__(self, name):
        timer = self

        class _Stage:
            def __enter__(self):
                self.t = time.perf_counter()

            def __exit__(self, *exc):
                timer.stages[name] = timer.stages.get(name, 0.0) + time.perf_counter() - self.t
        return _Stage()

    def report(self, title):
        total = sum(self.stages.values())
        print(f"\n{title}")
        for name, t in self.stages.items():
            print(f"  {name:<10s} {t * 1000:8.0f} ms")
        print(f"  {'total':<10s} {total * 1000:8.0f} ms")
        print(f"  peak RSS   {peak_rss_mb():8.0f} MB")
        return total


def legacy_pipeline(path, k=5, timer=None):
    """What the pre-v2 /color_analyze route did, split into stages."""
    sys.path.insert(0, os.path.join(ROOT, "tests"))
    import legacy_engine as legacy
    import matplotlib.pyplot as plt
    plt.show = lambda: None
    cfg = legacy.AnalysisConfig(n_clusters=k, L_thresh=30.0, C_thresh=0.1, ab_step=1.0, shrink_img=1.0,
                                random_state=42, cluster_features={"L": 0, "a": 1, "b": 1, "C": 0, "h": 0})
    seg = object.__new__(legacy.ColorSegmenter)
    seg.cfg, seg.image_path, seg.is_3d = cfg, path, False
    with timer("load"):
        seg.full_rgb_flat, seg.original_shape, seg.valid_mask = seg._load_image_with_mask()
        seg.rgb_flat = seg.full_rgb_flat[seg.valid_mask]
        seg.total_valid_pixels = seg.rgb_flat.shape[0]
    with timer("lab"):
        seg.lab_flat = legacy.rgb2lab(seg.rgb_flat.astype(float) / 255.0)
        seg.L, seg.a, seg.b = seg.lab_flat[:, 0], seg.lab_flat[:, 1], seg.lab_flat[:, 2]
        seg.C = np.hypot(seg.a, seg.b)
    with timer("bins"):
        seg.is_achro = (seg.L < cfg.L_thresh) | (seg.C < cfg.C_thresh)
        seg.is_chroma = ~seg.is_achro
        seg._quantize_bins()
    with timer("kmeans"):
        seg.run_clustering()
    with timer("render"):
        import tempfile
        out = tempfile.mkdtemp()
        viz = legacy.ColorVisualizer(seg)
        viz.plot_panels(highlight_clusters=True, title_suffix="(Clustered)")
        viz.plot_pie(by="cluster")
        for kk, c in seg.clusters.items():
            viz.visualize_mask(seg.get_cluster_mask(c["label"])["mask"], title=c["label"])
        for i, num in enumerate(plt.get_fignums()):
            plt.figure(num).savefig(os.path.join(out, f"{i}.png"), bbox_inches="tight", dpi=100)
        plt.close("all")
    return {c["label"]: round(float(c["percent"]), 2) for c in seg.clusters.values()}


def v2_pipeline(path, k=5, timer=None, **kw):
    from flaca import bench_stages
    return bench_stages(path, k=k, timer=timer, **kw)


def http_flow(client, data, timings=None):
    """The web app's flow from upload to a ready results page (detection on, as by default).
    Returns the asset URLs the results page loads first."""
    def step(name, fn):
        t = time.perf_counter()
        out = fn()
        if timings is not None:
            timings[name] = timings.get(name, 0.0) + time.perf_counter() - t
        return out
    up = step("upload", lambda: client.post("/api/v1/uploads", files={"file": ("photo.jpg", data, "image/jpeg")}).json())
    uid = up["id"]
    step("check page", lambda: (client.get(f"/color/check/{uid}"), client.get(up["preview_url"])))
    step("detect", lambda: client.post(f"/api/v1/uploads/{uid}/detect", json={}))
    step("check page", lambda: client.get(f"/api/v1/uploads/{uid}/mask.png"))
    r = step("analyze", lambda: client.post("/api/v1/analyses", json={"upload_id": uid, "params": {"k": 5}}).json())
    step("results page", lambda: client.get(r["url"]))
    meta = step("results page", lambda: client.get(f"/api/v1/analyses/{r['id']}").json())
    if timings is not None:
        t = time.perf_counter()
        client.get(f"/api/v1/uploads/{uid}/suggest-k")
        timings["(suggest k, in parallel)"] = time.perf_counter() - t
    return [meta["preview"]["photo_url"], meta["preview"]["labels_url"], "/static/js/results.js",
            "/static/js/labelview.js", "/static/js/charts.js"]


def http_bench(path):
    """Upload -> analysis -> results page -> everything the page needs for its first view."""
    from fastapi.testclient import TestClient
    import app as app_module
    with open(path, "rb") as f:
        data = f.read()
    timings = {}
    with TestClient(app_module.app) as client:
        t0 = time.perf_counter()
        assets = http_flow(client, data, timings)
        t_assets = time.perf_counter()
        for a in assets:
            client.get(a)
        timings["results page"] += time.perf_counter() - t_assets
        dt = time.perf_counter() - t0 - timings["(suggest k, in parallel)"]
    for name, t in timings.items():
        print(f"  {name:<26s} {t * 1000:7.0f} ms")
    print(f"\nHTTP upload -> results page ready: {dt * 1000:.0f} ms  ({len(assets)} assets)")
    print(f"  peak RSS   {peak_rss_mb():8.0f} MB")
    return dt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mp", type=float, default=12, help="image size in megapixels (default 12)")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--legacy", action="store_true", help="benchmark the pre-v2 engine")
    ap.add_argument("--http", action="store_true", help="end to end through the current web app")
    ap.add_argument("--full-res", action="store_true", help="v2 only: analyze at full resolution")
    args = ap.parse_args()

    path = bench_image(args.mp)
    from PIL import Image
    with Image.open(path) as im:
        print(f"image: {os.path.relpath(path, ROOT)}  {im.size[0]}x{im.size[1]} "
              f"({im.size[0] * im.size[1] / 1e6:.1f} MP)")
    if args.http:
        http_bench(path)
        return
    timer = Timer()
    if args.legacy:
        res = legacy_pipeline(path, k=args.k, timer=timer)
        timer.report("pre-v2 engine (legacy), default web settings")
    else:
        res = v2_pipeline(path, k=args.k, timer=timer, full_res=args.full_res)
        timer.report("v2 engine, " + ("full resolution" if args.full_res else "default settings"))
    print("  clusters  ", res)


if __name__ == "__main__":
    main()
