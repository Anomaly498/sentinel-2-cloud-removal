# Frontend Review — Sentinel Cloud Reconstruction Dashboard

**Review date:** 2026-12-06

**Deployment reviewed:** [sentinel-cloud-reconstruction.glacialbeaver64.chatgpt.site](https://sentinel-cloud-reconstruction.glacialbeaver64.chatgpt.site/)
**Verdict:** **Not Ready** for integration with the repository's Python backend.

## 1. Scope and evidence labels

- **Verified** means directly observed in the live page, local source, or repository file listing.
- **Not verified** means the relevant source, server, request trace, or input was unavailable or intentionally not exercised.
- No source or backend files were changed. No satellite data was selected or uploaded, and no backend endpoint was called.

## 2. Live deployment test results

### Initial load and rendering

The first browser view was blank, with the root element empty and a Cloudflare challenge script present. One page reload then loaded the dashboard successfully. The desktop hero and workspace layout rendered with no visible broken image assets or obvious spacing/rendering defects. The visual design uses CSS and inline iconography; no broken `<img>` elements were observed.

The desktop viewport was approximately 1536 × 720. Main navigation to **Workspace**, **Evaluation**, and **The model** worked and scrolled to the corresponding sections.

### Interaction checks

| Control | Result |
|---|---|
| Workspace / Evaluation / The model navigation | Worked in the tested desktop session. |
| Imagery picker | Opened an input dialog; no data was selected. |
| Scene batch raster chooser | Opened the browser file chooser; it allowed multiple files. No files were selected. The dialog specified TIFFs, one band per file, 13 ordered bands, and a 150 MB per-file limit. |
| Reference chooser | Opened a single-file chooser. No file was selected. |
| Mask chooser | Opened a single-file chooser. No file was selected. The input advertises `.tif,.tiff`. |
| Cloud-region evaluation tab | Selected successfully and displayed that aligned reference data and a validated pixel-level mask are required. Metrics remained unavailable. |
| Empty-scene state | Shows dashes/no-evaluation messaging; evaluation and reconstruction-dependent controls are disabled. No fabricated numeric results were displayed. |
| Map view | **Failed.** Selecting Map caused the app content to disappear. The console logged a failed dynamic import for `assets/MapView-Biwo7FTX.js`. A reload restored the dashboard. No HTTP response code for the chunk request was available. |
| Export GeoTIFF | Disabled with “Python export service not configured.” |

The upload interactions were tested only to the file-picker boundary. No file contents were supplied, so file parsing, metadata validation, server transmission, progress, success and error handling after upload remain untested.

### Responsive behavior

The page was inspected at a 390 × 844 mobile viewport. The header collapsed to a hamburger menu, the hero and workspace stacked vertically, and the mobile navigation menu opened. Measured document width did not exceed the viewport (`innerWidth` 390, document `scrollWidth` 384). The wide 13-band table uses an internal horizontal scroller (346 px visible area, 960 px table content) rather than forcing page-wide horizontal scrolling. The desktop viewport was restored afterward. The upload dialog was not comprehensively exercised at mobile size.

### Console and network observations

The browser console contained one application-relevant error:

```text
TypeError: Failed to fetch dynamically imported module:
https://sentinel-cloud-reconstruction.glacialbeaver64.chatgpt.site/assets/MapView-Biwo7FTX.js
```

Three additional console errors said an asynchronous message listener's channel closed. The page also contained a `plasmo-overlay-0` browser extension UI, so those messages appear extension-related; their origin was not independently proven. The browser inspection interface exposed console logs but not a complete failed-request/network panel. Apart from the failed map module, HTTP statuses and the full request list are therefore **not verified**.

## 3. Frontend source availability

The deployed interface's source is **not present in the project checkout**. A search under `C:\collegeProject` found no frontend `package.json`, lockfile, `index.html`, TypeScript/JSX source, or frontend ZIP. The local project has `app.py`, a minimal Streamlit shell, and Python service modules; those are not the source for the deployed React-style dashboard. The repository's configured GitHub project also lists the Python application and processing files but no frontend package or source tree ([repository](https://github.com/Anomaly498/sentinel-2-cloud-removal)).

To review the frontend implementation and wire it safely, please obtain from Abhishek:

1. The complete frontend source ZIP or the GitHub repository URL for this deployed UI.
2. `package.json` and the package-manager lockfile.
3. All page, component, router, and state-management source files.
4. Styling, fonts, icons, and other source assets.
5. API configuration, endpoint definitions/request and response contracts, and setup/build/deployment instructions.
6. An `.env.example` containing variable names and placeholder values only, with no credentials or secrets.

## 4. Local Python backend and integration findings

### Existing backend APIs

The repository has callable Python service functions, not a web API server:

- `src.app_services.validation.validate_preprocessing_inputs()` checks paths and metadata, requires the exact DSen2 channel labels, 13 separate single-band rasters, a reference raster, and a cloud-mask raster.
- `src.app_services.inference_service.run_configured_inference()` calls preprocessing and the existing batched DSen2-CR adapter. `run_preprocessed_inference()` accepts a `PreprocessedSample`; the model receives `[N,13,H,W]` float32 arrays/tensors. The no-SAR model does not consume the mask, but the pipeline carries it.
- `src.app_services.export_service.export_reconstruction()` delegates patch stitching, explicit scaling/clipping policy, and GeoTIFF writing to the existing inference modules.
- `src.app_services.evaluation_service.evaluate_reconstruction()` delegates metrics to `src.evaluation.metrics` and accepts optional mask-based cloudy/clear metrics.

The project `app.py` renders Streamlit file-uploader controls and status text; it does not call these service functions. The local source search found no FastAPI/Flask app, HTTP route decorators, CORS middleware, API base URL, or frontend `fetch`/Axios integration in `app.py`, `src/`, or `requirements.txt`. Streamlit is present, but there is no configured REST endpoint for the deployed frontend to call. The deployed UI itself states **“Inference unavailable · backend not connected,” “Python API not configured,”** and **“Python export service not configured.”**

### Contract mismatches

The deployed UI correctly communicates the model’s optical-only nature and gives the exact order:

`B01, B02, B03, B04, B05, B06, B07, B08, B8A, B09, B10, B11, B12`

It also says scene input requires 13 separate single-band TIFFs, rejects a single multiband GeoTIFF for this workflow, supports file-to-slot assignment, and warns that filenames do not prove spectral identity or calibration. It distinguishes a cloud-free reference from a mask and says SAR is not used.

However, the live dialog describes the reference as “optional for reconstruction” and the cloud mask as optional evaluation-only data. The current Python `PreprocessingConfig`/`preprocess_sample()` path requires both `reference_raster` (to define the target grid) and `cloud_mask_path`; `validate_preprocessing_inputs()` rejects a missing mask. The no-SAR model does not use the mask as a model input, but the current pipeline still requires one to preprocess the sample. The frontend’s stated “send only the 13 scene bands” workflow therefore does not match the local callable service contract.

The UI says bands must already have matching dimensions and a common spatial grid. The local pipeline can geospatially align separate input bands onto a reference grid, so this wording may be stricter than necessary. Conversely, the UI does not make the required reference grid a reconstruction prerequisite, despite the backend requirement. Exact CRS/transform checks, nodata behavior, resampling, calibrated units, and server-side band validation were not exercised in the browser because no files were selected.

### API and response handling

No deployed API base URL, endpoint, request payload, response schema, CORS policy, timeout, or error contract could be confirmed because the frontend source and a Python HTTP service are absent. The page’s copy that selection stays local and that a future configured service receives only the 13 scene bands is an **advertised design statement**, not evidence that a request currently works. No upload or inference request was sent during this review. A successful reconstructed image, metrics response, or GeoTIFF download was not produced or tested.

## 5. Requirement compliance summary

| Requirement | Finding |
|---|---|
| Exact 13-band sequence | **Meets visibly.** The scene dialog displays the canonical sequence in backend order. |
| Separate single-band input | **Meets visibly.** Dialog says 13 separate single-band rasters and one band per file; batch chooser accepts multiple TIFFs. |
| Required input validation | **Partial/unverified.** The empty state tracks 0/13 and disables use; no raster was selected, so content-level or metadata validation was not exercised. |
| Optional reference distinction | **Clear in UI, incompatible with backend.** UI says optional for reconstruction; current pipeline requires a reference raster. |
| Cloud-mask distinction | **Clear in UI, incompatible with backend.** UI says optional evaluation-only; current pipeline requires a mask for preprocessing. |
| SAR | **Meets.** UI explicitly says SAR is not used. |
| Inference connected | **Meets honesty requirement.** UI explicitly says backend/API are not connected/configured. |
| Results only from actual results | **Meets in empty state.** Metrics are dashes and “no sample evaluated” rather than numeric placeholders. |
| Visualization stretch vs scientific values | **Meets visibly.** It explains independent 2–98% RGB contrast stretch, says brightness is not comparable, and says raw output/evaluation/export stay unchanged. |
| Map robustness | **Fails.** Map view triggers a missing/failed lazy-loaded module and leaves the application blank. |
| GeoTIFF export | **Not implemented/connected.** Disabled with a clear backend-not-configured explanation. |

## 6. Security and privacy observations

- No credentials or API keys were visible in the rendered page or captured console output.
- No data was selected or transmitted during this inspection.
- The UI advertises a 150 MB per-file limit and TIFF-only uploads. Because the upload source and server are unavailable, enforcement, aggregate request limits, MIME/content validation, temporary-file cleanup, storage permissions, authentication, rate limiting, and malicious-file handling are **not verified**.
- No `.env.example` or frontend source was available to audit for embedded secrets. Do not provide real credentials in the source bundle; supply only a sanitized example file.
- CORS and transport timeouts cannot be reviewed until a real endpoint and its configuration are supplied.

## 7. Prioritized fixes before integration

1. **P0 — Provide the frontend source and define the API contract.** Agree on an endpoint or a server-side adapter to the existing Python services, including request fields, response fields, authentication if applicable, file-size limits, timeouts, progress, and error behavior. The current Python services are not HTTP endpoints.
2. **P0 — Reconcile reference and mask requirements.** Decide whether the backend will gain a documented mask-free inference path and an explicit target-grid input, or whether the frontend must require a reference raster and trustworthy mask for the existing pipeline. Do not tell users they are optional while the service rejects their absence.
3. **P1 — Fix and verify Map view chunk delivery.** Resolve the failed `MapView-Biwo7FTX.js` dynamic import and add an error/fallback state so a map asset failure cannot blank the whole application.
4. **P1 — Validate actual raster content and geospatial metadata.** On the server, check single-band count, channel assignment, CRS, transform, dimensions, nodata, calibration/units, and alignment policy; do not rely on filenames or browser labels alone.
5. **P1 — Implement end-to-end status and output handling.** Verify upload progress/errors, inference loading/success/failure states, metrics returned by the Python code, and downloadable GeoTIFF handling against real response objects.
6. **P2 — Complete security review.** Confirm server-side request-size enforcement, secure temporary storage and cleanup, content validation, secrets management, CORS, and timeouts once the actual frontend and API source/config are available.

## 8. Readiness verdict

**Not Ready.** The visual shell is polished, the main section navigation works, the upload dialog communicates useful band-order and no-SAR requirements, and it avoids displaying fake metrics. Integration is blocked by the missing frontend source, absent HTTP API, frontend/backend mismatches for reference and mask requirements, and a Map-view chunk failure that blanks the page. The current review establishes visible behavior only; it does not establish secure or successful end-to-end file processing.
