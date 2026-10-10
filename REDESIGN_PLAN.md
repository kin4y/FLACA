# FLACA v2 redesign plan

You are working on FLACA, a FastAPI web app for archaeologists and conservators that measures colors on photos of objects (pottery, plaster, stone, textiles). It quantifies color groups in CIELab space and reports what percentage of the surface each one covers. Your job: optimize and redesign the whole project. **Every existing feature must keep working.** Make it faster without lowering result quality, add automatic shape detection and use it to improve the color results (plus optional texture classification), and make the UI clean and easy for non-technical users while keeping an advanced mode for experts.

Work through the phases in order. Commit after each phase, on the current branch. Before you start, read every file listed under "Current state", and skim `Documentation/FLACA_Documentation.pdf` and `Documentation/Color_Classification.pdf` to understand what the method is meant to do.

---

## Current state (read these first)

| File | Role |
|---|---|
| `app.py` | FastAPI app. Mounts `static_results/` and `temp_uploads/`, includes the routers, renders the home page. Has a lifespan cleanup task and token middleware from `hosting.py`. |
| `hosting.py` | Hosting features driven by env vars: `FLACA_TOKENS` (token gate, `?token=` stored in a cookie), `FLACA_ENABLE_MESH`, `FLACA_MAX_AGE_MIN`, `FLACA_MAX_SESSIONS`, cleanup loop, HEIC support via pillow-heif. **Keep all of this working.** |
| `config.py` | Directories, the in-memory `active_bundles` dict, `color_defaults`. |
| `ColorClassifier_manual.py` | Core engine: `AnalysisConfig`, `ColorSegmenter` (load RGBA, alpha becomes the valid mask, Lab conversion, chromatic/achromatic split by `L_thresh`/`C_thresh`, quantization into a*/b* bins of size `ab_step`, weighted KMeans on bins with feature weights L, a, b, C, hue), `ColorVisualizer` (matplotlib plots), plus the legacy wrappers `k_color_analysis` and `visualize_color_cluster`. |
| `routers/color.py` | Color analysis page. Form, then analysis, then results dashboard with clickable "buckets", each showing a pre-rendered matplotlib mask PNG. Also detects images that came from the mesh workflow through a `.json` sidecar file. |
| `routers/polygon.py` | Polygon cutter. The user draws polygons on a canvas; the server masks the image, replaces the background, can crop, and exports alpha or flat PNG, or sends the result to color analysis. |
| `routers/annotator.py` | Standalone Bootstrap page (its own HTML template, not `ui_templates`). Image adjustments (brightness, contrast, saturation, hue, gamma, blur, temperature, tint, denoise), pick a color with a sampling brush, weighted Lab-distance tolerance, three views (highlight, heatmap, isolated), named layers with toggleable and renamable sub-selections, KMeans cluster suggestions, PDF report, export/import of the project as JSON (version 3.0). Sessions are kept in `sessions`. |
| `routers/mesh_3d.py` | Upload OBJ plus texture, build a UV-coverage mask, run color analysis on the texture, then "wrap" per-cluster textures back onto the mesh in a 3D viewer. Reports area in m². |
| `ui_templates.py` | Shared CSS (dark theme) and `page_layout(main, sidebar, show_nav)`. |
| `Dockerfile`, `.dockerignore` | Deploy target: Oracle Cloud Always Free ARM VM (aarch64, 4 cores, 24 GB RAM). **Every dependency must have aarch64 wheels and must not cost money.** |

### Known problems to fix (found by reading the code)

**Speed**
1. `rgb2lab` from skimage runs in float64 on every pixel. A 12 MP photo means about 300 MB of temporary arrays and several seconds. Convert only the **unique colors** instead (pack RGB into uint32, then `np.unique` with `return_inverse`, then Lab of the uniques), or use `cv2.cvtColor` on float32 input. Check numerically against skimage: max ΔE < 0.5.
2. On the results page, every cluster mask is rendered as a separate matplotlib figure saved to PNG (`save_all_open_figures`). That is slow and leaves files on disk. Instead send one **label map** (uint8 PNG, pixel value = cluster id) plus the palette, and draw the highlight, isolate and outline views **in the browser on a canvas**. Switching clusters should then be instant.
3. The pyplot global state (`plt.show = lambda: None`, `plt.get_fignums()`) is not thread-safe and ties the engine to the web layer. Use `matplotlib.figure.Figure` (object API) or, better, render the a*b* scatter, the achromatic panel and the pie as **client-side SVG or canvas charts**. Keep a server-side matplotlib export only for the PDF and PNG downloads.
4. The CPU-heavy endpoints are `async def`, so they block the event loop. Make them plain `def` (FastAPI then runs them in its threadpool), or use `run_in_threadpool`, behind a semaphore of size `FLACA_MAX_PARALLEL` (default 2).
5. Annotator `/process` recomputes the adjustments **and** the full Lab conversion on every slider or color change. Cache the adjusted image and its Lab version, keyed by the adjustment values; when only color or tolerance changes, recompute only the distance.
6. Annotator: `fastNlMeansDenoisingColored` is very slow. Keep it, but run it only when its slider changes, cache the result, and show a spinner.
7. Analysis runs at full resolution by default (`shrink_img=1.0`). Use an automatic **working resolution**: analyze at ≤ 2 MP by default (cluster percentages barely change; you will prove this in Phase 0), and offer "full resolution" as an option in advanced mode.
8. KMeans uses `n_init=10` on up to tens of thousands of bins. Keep the results identical in quality, but consider `n_init="auto"` with k-means++ and check the result against the golden tests. Also cache: the same image with the same parameters returns the cached result.

**Correctness and quality**
9. **The m² values in the mesh workflow are wrong in general.** Percentages are counted per **texture pixel**, but different parts of the texture map (UV islands) cover different real surface areas per pixel. Fix this: rasterize a per-pixel "face area per texel" weight map (for each triangle, its 3D area ÷ its UV pixel area), and compute the m² for each cluster as the weighted sum. Also, `mesh.area` is in **model units**. Add a unit selector (m, cm, mm) and stop assuming meters.
10. Inconsistent defaults: `AnalysisConfig` has `L_thresh=10, C_thresh=6`, while the router uses `L_thresh=30, C_thresh=0.1`. With `C_thresh=0.1` almost nothing counts as achromatic (grey or neutral). Pick one documented default set in one place.
11. Annotator percentages are relative to the **whole image, including the background**. Once shape detection exists, report percentages relative to the object mask (show both).
12. `run_clustering` silently reduces k when there are too few bins and changes `self.cfg.n_clusters`. Tell the user instead.
13. Annotator endpoints crash with a 500 error on an expired `sid` (`sessions.get` returns None). Return a clean "session expired, please re-upload" response, and handle it in the UI.
14. The annotator PDF writes temp files into the working directory (`temp_*.jpg`). Use in-memory buffers instead.
15. `color_form` puts unescaped values into HTML (`preprocessed_file`, `reuse_path`). Escape everything (`html.escape`), or move to templates.

---

## Phase 0: Safety net (do this first)

- Commit the current working tree (`git add -A && git commit`) so there's a clean baseline.
- Add `tests/` with pytest:
  - **Golden tests**: 4–6 small sample images in `tests/data/`. Generate synthetic ones: a flat two-color object on a white background with an alpha channel; a gradient; noise with stains; one real-looking photo, either downscaled from `media/` or made procedurally. Record the **current** engine's cluster percentages and RGB centers as JSON before you change anything.
  - Acceptance rule for the rest of the project: for the same parameters, every cluster percentage stays within **±0.5 percentage points** and every cluster center within **ΔE₀₀ < 2** of the golden values (match clusters by Hungarian assignment on center distance). If a change improves quality on purpose (e.g. Phase 3 smoothing), it must be an **opt-in option** whose default-off path still passes the golden tests.
  - Smoke tests through FastAPI `TestClient` for every route: polygon cut (alpha, flat, crop), color analysis, annotator upload/process/save/toggle/rename/cluster/report/export/import, mesh upload with a tiny generated OBJ (a two-triangle quad with UVs), token middleware on and off.
- Add `bench.py`: times a 12 MP image through the analysis and prints a per-stage breakdown (load, Lab, bins, kmeans, render). Record the numbers in the README before and after.

## Phase 1: Restructure the engine (no visible changes)

Create a package `flaca/`:
- `flaca/io.py`: load any image (PIL plus pillow-heif), EXIF auto-rotation (`ImageOps.exif_transpose`, currently missing, so phone photos can come out sideways), RGBA becomes rgb plus valid mask, working-resolution downscaling (area interpolation).
- `flaca/color.py`: fast Lab via unique colors, chroma/achroma split, binning, weighted KMeans, results as plain dataclasses (no matplotlib). Keep the legacy names `ColorSegmenter`, `AnalysisConfig`, `k_color_analysis`, `visualize_color_cluster` as a thin compatibility layer in `ColorClassifier_manual.py` that imports from the package.
- `flaca/render.py`: label-map PNG, palette JSON, server-side matplotlib figures (object API) for PDF/PNG export only.
- `flaca/report.py`: shared PDF, CSV and JSON report generation used by every tool.
- `flaca/sessions.py`: one session store for all tools, with timestamps, LRU eviction, and cleanup through `hosting.py`. Replace both `active_bundles` and the annotator's `sessions`.
- Routers stay thin: parse the request, call the engine, return the response.

All golden tests must pass at the end of this phase, and the benchmark should already be much faster.

## Phase 2: Speed (targets)

Apply the speed fixes 1–8 above. Targets on the Oracle ARM VM (approximate this with the local benchmark):
- 12 MP photo, default settings, upload to finished results page: **< 3 s** (currently roughly 10–30 s).
- Clicking between clusters on the results page: **instant** (no server call).
- Annotator tolerance/color change: **< 150 ms** server time for a 1000 px image; adjustment slider change < 400 ms (except denoise).
- Peak memory for a 24 MP image: < 1.5 GB.

## Phase 3: Shape detection (new, the main feature)

Goal: FLACA should find the object automatically, so most users never need the polygon tool, and then use the object's shape and structure to improve the color results.

### 3a. Automatic object/background segmentation, lightweight and free
Build a layered approach, all running on CPU:
1. **Default (no extra download): classical pipeline** in `flaca/shape.py`:
   - Estimate the background from a border strip (median Lab of the outer 5% of the image) and compute each pixel's Lab distance to that background.
   - Initialize **GrabCut** (`cv2.grabCut`) from a rectangle 3% inset from the image edges, refined with the distance map (pixels very close to the background color are marked definite background, those far away probable foreground). Run at ≤ 1 MP and upscale the mask.
   - Clean up: morphological open/close, keep the largest connected component (plus any others > 2% of the image area, as an option for multiple sherds), fill holes.
   - Return the mask **and** an editable polygon (`cv2.findContours` then `approxPolyDP`), so the result opens in the polygon cutter as a **starting point the user can correct**.
2. **Optional "smart" mode: click-to-segment with a small ONNX model.** Use `onnxruntime` (aarch64 wheels exist, free) with **MobileSAM** or **EfficientSAM/SAM2-tiny** exported to ONNX. Download the model on first use into `models/` (gitignore it, and note `sam2_b.pt` is already ignored). The user clicks on the object (positive) or background (negative) and gets a mask. Hide this feature cleanly if the model isn't present. Never make it a hard dependency.
3. Wire it in:
   - **Color analysis**: a "Detect object automatically" toggle, on by default, that shows the detected outline over the image with "Looks good / Adjust outline" buttons. "Adjust" opens the polygon editor preloaded with the detected polygon.
   - **Polygon cutter**: an "Auto-detect" button that fills in the polygon(s).
   - **Annotator**: percentages relative to the object mask.

### 3b. Shape-aware color classification (opt-in, advanced mode)
- **Spatial smoothing:** after per-pixel clustering, compute **SLIC superpixels** (`skimage.segmentation.slic`, at working resolution) and optionally relabel each superpixel by majority vote, weighted by the pixel counts. This removes salt-and-pepper noise from glare and dust. Expose it as "Clean up speckles" with strength = superpixel size.
- **Edge-ring exclusion:** optionally ignore a band of N px inside the object outline, where shadows and edge glare distort the colors. Show the excluded band in the preview.
- **Highlight/shadow handling:** optionally flag pixels with very high L* and low chroma (specular glare) or very low L* (deep shadow) as "unreliable", show them hatched, and leave them out of the percentages (with that count reported separately).
- **Region statistics per cluster** (always computed, shown in advanced mode): number of connected patches, largest patch %, mean patch size, and spatial spread (whether the color is concentrated or scattered). Archaeologists use this to tell, for example, one big stain from many small spots.
- **Object shape descriptors** (shown in a "Shape" card): area in px (and cm² if a scale is set), perimeter, bounding box, aspect ratio, circularity, convexity/solidity, equivalent diameter, and orientation. Add an optional **scale**: the user draws a line on a scale bar and enters its length. Use it for all area results (and for the mesh-free workflow's cm² values).

### 3c. Texture classification (opt-in, advanced mode)
- Per superpixel, compute cheap texture features: **LBP histogram** (`skimage.feature.local_binary_pattern`, uniform, P=8, R=1 and 3), local standard deviation of L*, and gradient energy.
- "Texture groups" mode: KMeans (k selectable, default 3) on these features, restricted to the object mask, with results shown and exported the same way as color clusters (e.g. "smooth/glazed", "rough/corroded" are labels the user assigns).
- "Color × texture" mode: a cross table showing how much of each color cluster lies in each texture group.
- Keep it fast: compute features only once per image at working resolution, and cache them.

### 3d. Helpers for choosing k (both modes)
- **Suggested k**: run KMeans for k = 2…10 on the bins (cheap, because bins ≪ pixels) and suggest k with a silhouette score (sample-weighted) plus an elbow check. In easy mode, preselect it with the text "We found about N distinct colors"; in advanced mode, show the curve.
- Color naming: give each cluster a human name (nearest of ~30 named colors in Lab, e.g. "reddish brown", "pale grey") and optionally its **Munsell** approximation, since archaeologists use Munsell. Use a bundled lookup table; no network access.

## Phase 4: UI redesign

### Principles
- One consistent design system for **all** tools, including the annotator, which currently has its own Bootstrap page. Remove Bootstrap and use the shared CSS.
- **Easy mode by default.** An "Advanced" switch in the header (remembered in `localStorage`) reveals the expert controls. Never remove a parameter that exists today; move it into Advanced mode.
- Plain words in easy mode. Examples: "How many colors?" (with the suggested value) instead of "K"; "Ignore dark and grey areas" instead of `L_thresh`/`C_thresh`; "Detail level" instead of `ab_step`; "Speed vs. precision" instead of `shrink_img`. Advanced mode shows the technical names next to the friendly ones.
- Every step should show what happens next. Use a clear 3-step flow for color analysis: **1 Upload → 2 Check the object outline → 3 Results.**
- Light **and** dark theme (follow the system, with a toggle), accessible contrast, keyboard focus states, no layout that needs horizontal scrolling at 1280 px.
- Drag-and-drop upload with a preview; show a progress or spinner state on every long action; friendly error messages (no stack traces, no raw exception text). Log details on the server.
- Desktop-first (mobile is out of scope), but don't break on narrow windows.

### Pages
- **Home**: three large cards ("Measure colors", "Mark colors by hand" (annotator), "Cut out an object" (polygon)), plus "3D model" when enabled. Each card has one sentence and a small example image. Add a short "How it works" strip.
- **Color analysis results**:
  - Left: the image with a canvas overlay. View modes: original, highlight cluster, isolate, outline all clusters, cluster map (recolored). Hover shows the cluster under the cursor.
  - Right: cluster list (color swatch, name, %, optional cm²/m², patch count in advanced mode). Click to highlight; double-click to rename; show/hide; **merge two clusters** (new: drag one onto another, then recompute the percentages without re-running).
  - Below: charts (pie/bar, a*b* scatter, achromatic panel). Use client-side SVG, with a PNG download each.
  - Export bar: **PDF report**, **CSV**, **JSON (full parameters for reproducibility)**, label-map PNG, per-cluster mask PNGs as a ZIP.
  - "Change settings and re-run" keeps the uploaded image and the outline.
- **Annotator**: keep every feature. Put the adjustments in a collapsible panel with "Reset" per slider; layers in a clean list; a color picker with an eyedropper, brush-size preview, and live tolerance preview. Add undo/redo for layer operations.
- **Polygon cutter**: keep it all, add Auto-detect, vertex dragging, insert-vertex on edge click, delete with right-click, zoom/pan, undo/redo, and an "Analyze colors" button that carries the mask over without writing a temp file name into the URL (use a session id).
- **3D**: keep the workflow, add the unit selector and the corrected area weighting, and show per-cluster areas in the viewer legend.

### Implementation
- Move the HTML out of Python strings into **Jinja2 templates** (`templates/`) and static JS/CSS into `static/`. Write plain JS modules, no build step. Use small, pinned, CDN-free libraries vendored into `static/vendor/` if needed (e.g. three.js is already used by the mesh viewer; vendor that pinned version so the site works without third-party CDNs).
- Add a JSON API (`/api/v1/...`) the pages call. Keep the old URLs working (redirect to the new pages).

## Phase 5: Reports and reproducibility
- One report module for all tools. The PDF contains: input thumbnail, detected outline, all parameters, FLACA version + git hash, cluster table (name, Munsell approx., Lab center, RGB/hex, %, area, patch stats), charts, cluster map, and timestamp. Add a "Reproduce" section: the JSON parameters that recreate the same result (fixed seed).
- Keep the annotator project export/import backwards compatible (read version 3.0 files, write 4.0).

## Phase 6: Hosting, cleanup and documentation
- Keep `hosting.py` behavior (tokens, cleanup, HEIC, mesh flag). Add `FLACA_MAX_PARALLEL` and `FLACA_MAX_UPLOAD_MB` (default 40; reject larger uploads early with a friendly message).
- The Dockerfile must stay aarch64-compatible. The ONNX model is downloaded at runtime into a volume, not baked into the image.
- Update `requirements.txt` (pinned), the README (user guide in plain language for each tool, an "Advanced" section explaining every parameter, the benchmark table before/after, hosting instructions for Oracle Cloud Always Free), and delete obsolete code only after the tests prove the replacement works.
- Final check: all tests green, benchmark targets met, every route manually opened with the token gate on, and screenshots of the new UI saved to `media/` (update the README screenshots).

---

## Rules for the agent
- Don't change result numbers silently. Anything that changes percentages compared to the golden tests must be opt-in and labeled.
- Prefer numpy/OpenCV vectorization over new heavy dependencies. Allowed new dependencies: `jinja2`, `onnxruntime` (optional), nothing that needs a GPU, nothing paid, nothing without aarch64 wheels.
- Keep commits per phase with clear messages. If a phase turns out much bigger than expected, finish a working subset, commit, and list what remains in `TODO.md`.
- At the end, write a short summary for the user: what changed, the before/after benchmark numbers, which features are new, and anything you couldn't finish.
