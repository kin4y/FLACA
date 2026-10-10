# TODO (v2 redesign)

Phases 0–4 are done and committed. What is left:

## Phase 4: UI redesign (done)
- [x] Home links and old URLs: `/annotator`, `/mesh_upload` and `/view_mesh/...` redirect to the new pages
      (tests in `tests/test_routes.py`).
- [x] Browser tests re-run after the results-page rewrite; new ones for rename, merge (drag and keyboard),
      hide, the annotator, the 3D viewer, and layout/contrast. They found that renaming by double-click never
      worked (the list was rebuilt between the two clicks); fixed.
- [x] Annotator on the shared design (Jinja2, no Bootstrap) at `/annotate`, API at `/api/v1/annotator/*`
      with `/annotator/*` as aliases; collapsible adjustments with a reset per slider, category list with
      rename/delete/toggle, undo/redo, eyedropper with live preview, brush-size preview, live tolerance
      preview (thresholded in the browser, exactly the pixels the server saves), a "Categories" view.
- [x] 3D model (fix #9): per-texel surface weights, unit selector (m / cm / mm, changeable later),
      `/api/v1/meshes` creates the upload session directly, viewer as a template with three.js 0.126.0
      vendored in `static/vendor/`, per-cluster areas and surface shares in the legend.
- [x] Friendly 500 handler and 404/405 pages (JSON for API callers, details only in the server log).
- [x] `ui_templates.py` removed.
- [x] Accessibility and layout: WCAG AA text contrast and no sideways scrolling on every page in both themes
      and modes at 1280 and 768 px (`tests/test_browser.py::test_layout_and_contrast`), visible skip link,
      keyboard merge (M, then Enter), focus kept on re-render, arrow-key panning in the canvas tools.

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
