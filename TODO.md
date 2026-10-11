# TODO (v2 redesign)

All phases of `REDESIGN_PLAN.md` (0–6) are done and committed. What is still open is at the end.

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

## Phase 5: reports and reproducibility (done)
- [x] Annotator PDF rebuilt in the shared report style (summary table, one section per category with its
      selections, suggested colors, how the selections were made; photos stored as JPEG).
- [x] Annotator projects are saved as format 4.0 (lossless photo, every mask, the object, adjustments, last
      tool settings); import reads 4.0 and 3.0 (`tests/data/annotator_project_v3.json` was saved by the
      pre-v2 code).
- [x] `tests/test_reproduce.py`: the JSON export's "reproduce" block re-creates the same result for every
      kind of outline. Needed two fixes: GrabCut is now seeded (the same photo gave outlines differing by up
      to 618 px), and the JSON carries the exact outline mask for automatic and smart outlines. New:
      `POST /api/v1/analyses/reproduce` and "Repeat an earlier analysis" in step 2 (Advanced).

## Phase 6: hosting, cleanup, documentation (done)
- [x] Dockerfile (aarch64): optional `onnxruntime` (`--build-arg WITH_SMART=1`), model files in a volume
      (`FLACA_MODELS_DIR=/home/user/models`), `FLACA_GIT_HASH` build argument, proxy headers trusted (secure
      token cookie behind HTTPS). Built and run on linux/arm64: all non-browser tests pass in the image, smart
      selection downloads into the volume and runs.
- [x] `jinja2` pinned, `requirements-optional.txt` (`onnxruntime`), Playwright in `requirements-dev.txt`.
      All 53 packages have aarch64 wheels for Python 3.13. `--platform manylinux2014_aarch64` alone is too
      strict (numpy ≥ 2.3 publishes `manylinux_2_28` wheels only); the README gives the command with both tags.
- [x] README: a user guide for each tool, every parameter, the method, what changed in v2 (thresholds,
      working resolution, 3D areas), Munsell provenance, Oracle Cloud Always Free and Hugging Face hosting,
      settings, development, benchmark; new screenshots in `media/` (`tools/make_screenshots.py`).
- [x] Final check: `tests/test_all_routes.py` opens all 69 routes with the token gate on (and fails if a
      route is left out) and checks that every route is refused without the token; 164 tests pass; the speed
      and memory targets are met on the benchmark machines (see the README).

## Open
- Measure on an actual Oracle Ampere A1 VM. The README's numbers come from an Apple M1 and from the Linux ARM
  image on it (12 MP upload to results: 1.4 s and 1.7 s). The A1's cores are slower, so expect about 3 s
  there, at the limit of the < 3 s target.
- The effect of the new default thresholds quoted in the previous TODO (median 0.2 pp, worst 3.4 pp) could not
  be reproduced. The README gives the re-measured numbers: median 0.11 pp, worst 1.42 pp with the old web
  form's settings; up to 9.7 pp in one of 18 golden cases with other settings.
- Ideas (not in the plan):
  - A seed-stability indicator for k-means: results can shift when the input changes slightly.
  - Optional conversion of embedded ICC profiles (e.g. Display P3) to sRGB.
