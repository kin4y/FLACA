# TODO (v2 redesign, after the Phase 4 WIP commit)

Phases 0–3 are done and committed. Phase 4 is partly done. What is left:

## Phase 4: UI redesign (in progress)
- [ ] `tests/test_routes.py::test_home` still expects the old home links. Update it to
      `/color`, `/annotate`, `/cut` and `/mesh`, and check that the old URLs redirect.
- [ ] Re-run the browser tests (`tests/test_browser.py`) after the rewrite of the results
      page (rename, hide, merge, export bar). Add browser tests for merge and rename.
- [ ] Annotator: Jinja2 template on the shared CSS (no Bootstrap), collapsible adjustments
      with a reset per slider, a clean layer list, eyedropper, brush-size preview, live
      tolerance preview, undo/redo for layer operations. `/api/v1/annotator/*` routes, with
      `/annotator/*` kept as aliases. `/annotate` currently redirects to `/annotator`.
- [ ] 3D model (fix #9):
  - per-texel area weights (3D face area ÷ UV pixel area, rasterized). `routers/color.py`
    already reads `texel_weights` from the upload session, but nothing sets it yet.
  - a unit selector (m / cm / mm).
  - `process_mesh` should create the upload session directly.
  - the viewer as a template, with three.js 0.126.0 vendored into `static/vendor/` and
    per-cluster areas in the legend.
  - `/mesh` currently redirects to `/mesh_upload`.
- [ ] A friendly global handler for unexpected errors (500) and a 404 page.
- [ ] Remove `ui_templates.py` once the mesh pages are ported.
- [ ] Accessibility and layout pass: contrast, keyboard use, no horizontal scrolling at
      1280 px, narrow windows.

## Phase 5: reports and reproducibility
- [ ] Rebuild the annotator PDF in the shared report style.
- [ ] Annotator project export as version 4.0; import must read both 3.0 and 4.0.
- [ ] A test that the "Reproduce" JSON of a color analysis re-creates the same result.
      The color-analysis PDF, CSV, JSON and ZIP exports are already implemented.

## Phase 6: hosting, cleanup, documentation
- [ ] Dockerfile (aarch64):
  - optional `onnxruntime`
  - model files in a volume (`FLACA_MODELS_DIR`)
  - a `FLACA_GIT_HASH` build argument
- [ ] Pin the `requirements.txt` additions (`jinja2`), add `requirements-optional.txt`
      (`onnxruntime`), and check that aarch64 wheels exist for every dependency
      (`pip download --platform manylinux2014_aarch64 --python-version 3.13 --only-binary=:all:`).
- [ ] README:
  - a user guide for each tool
  - an "Advanced" section that explains every parameter
  - Oracle Cloud Always Free hosting instructions
  - changed defaults: L_thresh/C_thresh are now 10/6 instead of 30/0.1 (median 0.2 pp,
    worst 3.4 pp on the golden images)
  - the working-resolution deviation (color statistics stay at full resolution, see the
    study in the README)
  - Munsell data provenance
  - new screenshots in `media/`
- [ ] Final check: all tests green, benchmark targets met, every route opened with the
      token gate on. Then write the summary for the user.

## Ideas (not in the plan)
- A seed-stability indicator for k-means: results can shift when the input changes slightly.
- Optional conversion of embedded ICC profiles (e.g. Display P3) to sRGB.
