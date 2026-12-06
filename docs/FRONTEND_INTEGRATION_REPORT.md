# Dashboard Frontend Integration Report

## Scope and source handling

The downloaded source at `C:\Users\Rahul\Downloads\sentinel-dashboard-source\sentinel-dashboard` was inspected and left unchanged. A working copy is maintained at `frontend/` in this project. No deployment, backend, model, checkpoint, experiment, prediction, or satellite sample was changed.

The frontend is a React 19 single-page application built with Vite 6. It uses local tab state rather than a router. Its source separates React presentation (`src/App.jsx`, components), browser state (`src/hooks/`), TIFF parsing and validation (`src/optical.js`, `src/evaluation.js`, `src/imagery.js`), and service adapters (`src/services/`).

## Changes made

- `src/App.jsx` statically imports `MapView` and wraps it in a map-only error boundary. The previous lazy import created a separate MapView chunk; a stale or missing chunk could reject after the app loaded. The Map tab remains visible. On a map rendering error, the rest of the page stays available and the user gets an explicit reload action.
- `vite.config.js` now declares `/` as the deployment base by default and accepts a slash-delimited `VITE_BASE_PATH` for subpath deployments. This makes the generated asset prefix configurable instead of relying on an unexamined host default.
- The imagery selector now distinguishes cloudy input, successful reconstruction, optional reference, optional mask, and compare view. Reference and mask previews are marked display-only. They are not passed into the optical model request and do not alter output data.
- Reference upload now checks that the TIFF contains 13 bands and rejects band labels that contradict the declared order when those labels are present. Alignment and calibration are still checked for evaluation, not inferred from the preview.
- The expandable 13-band evaluation table renders the metric records returned by the evaluator. The report validator accepts a unique, canonically ordered subset of band records; missing records stay absent rather than being fabricated. The table remains horizontally scrollable on narrow screens.
- Added a frontend test for variable returned band records and invalid duplicate records, plus a 13-band reference-upload validation check.

## Current UI input contract

Reconstruction accepts exactly 13 separate `.tif`/`.tiff` single-band rasters, assigned in this order: `B01, B02, B03, B04, B05, B06, B07, B08, B8A, B09, B10, B11, B12`. The UI assigns filename-labeled files to slots or lets the user assign a file to a named slot; it never sorts unlabeled inputs or accepts SAR. A single multiband TIFF, JP2, PNG, and JPEG are not supported for model input. The browser preview cap is 150 MiB per file.

The reference is an optional 13-band cloud-free TIFF for evaluation only. The mask is an optional single-band TIFF for trustworthy pixel-level regional evaluation. Neither is required or included in the frontend reconstruction multipart request. Whole-image metrics use actual cloudy, output, and reference values; mask-specific metrics remain unavailable until a mask is validated and its semantics are confirmed. Display stretching only changes previews.

The browser checks band-slot completeness, file type, dimensions, CRS and transform where present. Reconstruction is blocked unless all 13 bands have a verified common CRS/affine grid; the app does not invent missing georeferencing. Client-side names and TIFF metadata cannot independently prove spectral identity or calibration. The service must repeat all checks. Inputs with no trustworthy georeferencing remain preview-only and cannot support evaluation alignment.

## Existing frontend service layer

The copied source already had a replaceable API boundary, so no duplicate API client was added:

- `src/services/config.js` only enables the service when `VITE_DSEN2_API_BASE_URL` is explicitly set.
- `src/services/http.js` owns fetch, request timeouts, aborts, binary responses and structured errors.
- `src/services/pythonBackend.js` sends the original 13 TIFF files and declared band order, polls actual job status, checks request/run identity, then decodes and validates the returned 13-band TIFF. It does not invent predictions or progress.
- `src/services/evaluationService.js` currently uses the browser's evaluator on actual raster files. It does not pretend that a Python evaluation endpoint exists.
- `src/services/exportService.js` downloads only an actual validated output artifact.

The optional frontend HTTP facade is specified in `frontend/docs/API_CONTRACT.md`. The listed `v1/...` URLs are requirements for a future real adapter; they are not existing Python routes.

## Verified backend integration blockers

The current Python project has a Streamlit shell and Python-callable services, but no FastAPI, Flask, or other HTTP route implementation was found under `src/` or `app.py`. Therefore the browser's `v1/scenes`, `v1/jobs`, `v1/reconstructions`, artifact, and export routes do not currently exist. Setting `VITE_DSEN2_API_BASE_URL` to the Streamlit address will not make those routes available. No upload or live inference was attempted.

There is also a workflow mismatch that must be fixed in a real backend/API implementation:

- `src/preprocessing/pipeline.py::PreprocessingConfig` currently requires both `reference_raster` and `cloud_mask_path`.
- `src/app_services/validation.py::validate_preprocessing_inputs` rejects `cloud_mask_path=None` and opens the reference raster as required.
- `src/app_services/inference_service.py::preprocess_for_inference` documents that a mask is currently required, although `run_preprocessed_inference` calls the no-SAR model adapter.

That contradicts the desired UX where only the 13 optical bands are required for reconstruction. The front end correctly does not require or send reference/mask to inference; the present Python service cannot complete that workflow through its existing wrappers without optional-grid and optional-mask support. A future API must derive its target grid from an explicitly selected real input/reference raster and preserve/validate its metadata, and the preprocessing sample/adapter must represent an absent mask without fabricating one. The reference and mask can remain optional evaluation inputs.

The HTTP contract also expects asynchronous job receipts and a downloadable GeoTIFF, while current Python services are synchronous Python functions returning in-memory preprocessing/inference structures and file output only when the export helper is called. An API owner must implement the real transport, job persistence, upload storage/limits, authentication policy, CORS, output artifact retrieval, and cleanup. No additional dependency or dummy service was added here.

## Verification status

- `npm ci` installed the existing lockfile dependencies (84 packages; 0 reported vulnerabilities). No dependency declarations or lockfile entries were added.
- `npm test`: **89 passed, 0 failed**.
- `npm run build`: **passed** with the default root base and with `VITE_BASE_PATH=/sentinel/`. The generated subpath HTML points to `/sentinel/assets/...` and `/sentinel/favicon.svg`.
- The production output contains one main `index-*.js` application bundle and no `MapView`-named chunk, so the former lazy MapView module request is no longer separate.
- Vite reports a dynamic/static import warning for `evaluation.js` and a main JavaScript bundle warning (637.12 kB minified, 197.30 kB gzip). The build succeeds; the main bundle is larger after bundling the map into the application entry.
- `git diff --check` reported no whitespace errors. It printed LF-to-CRLF notices for pre-existing `docs/DATA_RECOVERY_NOTES.md` and `docs/IMPROVEMENT_BACKLOG.md` changes, which were not part of this frontend task.
- No live backend endpoint was available to test. The existing adapter tests use controlled test doubles only; they do not establish real model-serving or network compatibility.
- A local preview was started, but the browser automation environment could not reach `127.0.0.1:3000` or `localhost:3000` (connection timed out). No interactive rendering or click-through is claimed. No live site deployment was changed. The production build verifies generated assets but not the target host's cache/CDN behavior or external map tile availability.

## Recommended next integration step

Implement and review a real Python HTTP facade around the existing application services. Before enabling it, resolve reference/mask optionality in preprocessing, define a genuine target-grid policy when no evaluation reference is uploaded, add explicit request/response and upload limits, then test one authorized sample through the real upload → validation → DSen2-CR preprocessing → inference → GeoTIFF artifact path. Only then configure `VITE_DSEN2_API_BASE_URL`.
