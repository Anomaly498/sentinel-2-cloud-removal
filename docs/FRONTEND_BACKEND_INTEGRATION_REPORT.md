# Frontend–Backend Integration Report

**Date:** 2026-12-06  
**Scope:** Connected the existing React frontend (`frontend/`) to the FastAPI backend (`src/api/main.py`) via `VITE_DSEN2_API_BASE_URL=http://127.0.0.1:8000` and verified the full browser workflow end-to-end against real `512×512` Sentinel-2 `whus2_cr/sample_001` GeoTIFFs (`data/whus2_cr/api_test_inputs/`).

---

## 1. Changed Files

- **Created:** `frontend/.env` (ignored by Git via root `.gitignore`)
  - Sets `VITE_DSEN2_API_BASE_URL=http://127.0.0.1:8000`.
- **Modified:** `src/api/main.py` (lines 54–63)
  - Updated `FRONTEND_ORIGINS` to support comma-separated origins from `DSEN2_FRONTEND_ORIGIN` and default to `["http://localhost:3000", "http://127.0.0.1:3000"]` (loopback Vite dev origins only; not exposed publicly).
- **Created:** `docs/FRONTEND_BACKEND_INTEGRATION_REPORT.md` (this report).

No changes were made to model architecture, checkpoints (`checkpoints/model_noSARcarl.hdf5`), preprocessing scaling, `sample_001/*.npy`, or existing experiment outputs.

---

## 2. API Contract Comparison & Mismatches Discovered

Inspected `frontend/src/App.jsx`, `frontend/src/services/pythonBackend.js`, `frontend/src/services/config.js`, `frontend/src/services/http.js`, `frontend/vite.config.js`, `frontend/docs/API_CONTRACT.md`, and `src/api/main.py`:

- **Routes & Payloads:** All reconstruction/export endpoints (`POST /v1/scenes`, `POST /v1/scenes/{sceneId}/validation`, `POST /v1/scenes/{sceneId}/preprocessing`, `POST /v1/reconstructions`, `GET /v1/jobs/{jobId}`, `GET /v1/artifacts/{artifactId}/download`, `POST /v1/reconstructions/{runId}/exports`) match `pythonBackend.js` and `API_CONTRACT.md` without requiring route changes.
- **CORS Origin Narrowing:** `src/api/main.py` previously allowed only the single string `http://localhost:3000` by default, which would reject browser requests if the Vite dev server (`--host 0.0.0.0 --port 3000`) was opened via `http://127.0.0.1:3000`. Updated to allow both `http://localhost:3000` and `http://127.0.0.1:3000` by default.
- **Evaluation Architecture Note:** As documented in `API_CONTRACT.md`, the React frontend evaluates locally in-browser (`rasterEvaluationService` in `frontend/src/services/evaluationService.js` + `frontend/src/evaluation.js`) using the actual uploaded cloudy bands, downloaded backend 13-band reconstruction GeoTIFF, and optional aligned reference/mask GeoTIFFs, rather than calling `POST /v1/reconstructions/{runId}/evaluation`. Both evaluation paths produce matching metrics on `sample_001`.

---

## 3. CORS & Connectivity Configuration

- `frontend/.env`:
  ```text
  VITE_DSEN2_API_BASE_URL=http://127.0.0.1:8000
  ```
- `src/api/main.py`:
  - `CORSMiddleware` allows `FRONTEND_ORIGINS` (`http://localhost:3000`, `http://127.0.0.1:3000` by default), `allow_credentials=False`, methods `["GET", "POST", "OPTIONS"]`, headers `["Content-Type", "Idempotency-Key"]`.
  - Backend bound locally to `127.0.0.1:8000` only.

---

## 4. Browser Workflow Test Results

Executed live headless Chrome (`Playwright` via `channel: 'chrome'`) against live `uvicorn src.api.main:app --host 127.0.0.1 --port 8000` (`DSEN2_DEVICE=cpu`) and live Vite dev server (`http://localhost:3000`):

1. **Connectivity indicator:** Footer displayed `Python API configured`.
2. **Incomplete upload handling:** Uploading 12 of 13 bands (`B01`–`B11`) showed `12 / 13 bands selected` and kept `Use 13 ordered bands` disabled.
3. **Validation error handling:** Uploading 1-band `cloud_mask.tif` into the `Reference` slot immediately displayed `.file-error`: `Cloud-free reference requires 13 spectral bands; found 1.`
4. **13-band upload & preview:** Adding `B12.tif` completed `13 / 13 bands selected`; confirming rendered `Original cloudy image` (`512 × 512 px · 13 bands`, `EPSG:32637`).
5. **Reconstruction without reference or mask:** Triggered `Run reconstruction` from `Processing status` (no reference or mask uploaded). All real backend stages (`upload`, `validation`, `preprocessing`, `inference`, `reconstruction`) polled to `Succeeded`, displaying `Inference completed. Reconstruction is available.` and rendering the `Reconstructed` layer.
6. **GeoTIFF export & download:** Clicking `Export GeoTIFF` triggered `POST /v1/reconstructions/{runId}/exports` and downloaded `export-b26617c5b58f4fc38e3035e8f8ea8540.tif` (`13,639,451` bytes).
7. **Optional evaluation with reference & mask:** Uploaded `clear_reference.tif` and `cloud_mask.tif`, configured `Calibrated units = TOA reflectance x 10000`, `PSNR data range = 10000`, confirmed band order/calibration and mask provenance (`1 = cloud · 0 = clear`), and ran `Evaluate actual raster values`:
   - **Whole image:** `MAE = 338.574`, `RMSE = 430.109`, `PSNR = 27.328`
   - **Cloud region (`89,880` validated cloud pixels):** `MAE = 385.791`, `RMSE = 482.238`, `PSNR = 26.335`
8. **Browser errors:** `Console errors: []`, `Page errors: []`.

---

## 5. Verifiable UI Evidence

- Reconstruction completed & rendered in workspace: `browser_reconstructed.png` (captured in conversation artifacts).
- Evaluation metrics & validated mask rendered: `browser_evaluation.png` (captured in conversation artifacts).

---

## 6. Test & Build Results

- **Frontend unit/integration tests (`cd frontend && npm test`):** `89 / 89` passed (`0` failed, `1250 ms`).
- **Frontend production build (`cd frontend && npm run build`):** Succeeded (`vite build && node scripts/export-docs.mjs`, built in `14.33s`, output in `frontend/dist/`).
- **Python test suite (`pytest -q`):** `153 passed, 2 skipped, 1 warning in 40.66s` (run after the `src/api/main.py` CORS edit).

---

## 7. Remaining Limitations

1. **In-memory backend job registry:** `src/api/main.py` stores scenes, preprocessed tensors, jobs, and runs in process memory (`1` worker only; restarting `uvicorn` clears active IDs).
2. **Temporal & mask caveats on `sample_001`:** `clear_reference.tif` (`2015-08-26`) precedes `cloudy` (`2015-09-05`) by 10 days, and `cloud_mask.tif` is derived from 60 m-quantized ESA `MSK_CLOUDS_B00.gml` polygons without cloud-shadow labels.
3. **Production bundle note:** `frontend/dist/` was built with `VITE_DSEN2_API_BASE_URL=http://127.0.0.1:8000` from `frontend/.env` for local verification; unset or change `VITE_DSEN2_API_BASE_URL` before deploying publicly.
