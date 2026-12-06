# React Dashboard Hosted by Streamlit

**Date:** 2026-12-06  
**Host command:** `streamlit run app.py`  
**Scope:** Host the canonical `frontend/` React dashboard using Streamlit Components v2 and connect it to the existing FastAPI services. The React source and standalone Vite workflow remain available.

## Architecture

- `app.py` is a lightweight Streamlit host. It reads `DSEN2_API_BASE_URL` (default `http://127.0.0.1:8000/`), checks `/v1/status`, and passes only the public API URL, checkpoint readiness and required band order to the component.
- `src/streamlit_component.py` registers the qualified Components v2 name `sentinel-2-cloud-removal.sentinel_react_dashboard` and references `dashboard.css` and `component.js` relative to the installed component manifest. Streamlit serves these from `/_stcore/bidi-components/sentinel-2-cloud-removal.sentinel_react_dashboard/`; the app-static URL is not used.
- The root `pyproject.toml` contains the PEP 517 build backend. `setup.cfg` defines the distribution name and its Streamlit dependency. The single component manifest is `sentinel_2_cloud_removal/pyproject.toml`; the package name matches the normalized distribution name so Streamlit 1.68.0 resolves the asset root to `sentinel_2_cloud_removal/` in editable installs and wheels.
- `frontend/src/streamlit.jsx` mounts the existing `App.jsx` and its CSS, Leaflet CSS, fonts and React components. `frontend/public/component.js` imports the sibling dashboard module and provides cleanup and event forwarding. `frontend/vite.streamlit.config.js` builds all assets into `sentinel_2_cloud_removal/frontend/` with relative asset URLs. The standalone Vite config is unchanged.
- The original browser `File` objects are uploaded as multipart TIFF files through `frontend/src/services/pythonBackend.js` to the existing `src/api/main.py` endpoints. Python remains authoritative for raster validation, preprocessing, inference, reconstruction, evaluation and export.
- Evaluation now uses the existing Python endpoint and `src/app_services/evaluation_service.py`. The API adapter returns the report structure consumed by the existing React evaluation UI. Cloud scoring is requested only for a user-confirmed mask; the selected cloudy label (1 or 255) is explicit and normalized by the API after validation.

## Runtime and data boundaries

The reconstruction workflow still requires exactly 13 separate single-band optical TIFFs in `B01, B02, B03, B04, B05, B06, B07, B08, B8A, B09, B10, B11, B12` order. Reference imagery is optional and used only for evaluation. A cloud mask is optional, is not passed to the no-SAR model, and enables regional scores only when its provenance and convention are confirmed. SAR is not requested or used.

Files remain in the browser until the React API client sends them directly to FastAPI with multipart `FormData`. The Streamlit bridge is limited to small JSON status and workspace events. No credentials are embedded in the frontend bundle. CORS defaults include the usual local Streamlit origins `localhost:8501` and `127.0.0.1:8501`; deployments can set the existing API's `DSEN2_FRONTEND_ORIGIN` to a comma-separated list containing the actual Streamlit origin. The public Streamlit preview does not include a deployed FastAPI backend; its UI may load with inference unavailable.

## Files involved in this integration

- Added or packaged `setup.cfg`, `sentinel_2_cloud_removal/__init__.py`, `sentinel_2_cloud_removal/pyproject.toml`, and the component bundle, styles, bootstrap, fonts, icon and licenses in `sentinel_2_cloud_removal/frontend/`.
- Updated `pyproject.toml`, `requirements.txt` (including local `-e .` installation), `.gitignore`, `.streamlit/config.toml`, `frontend/vite.streamlit.config.js`, `frontend/public/component.js`, `src/streamlit_component.py`, and the application integration notes.
- The old tracked `static/sentinel_dashboard/` bundle was removed. The standalone React app and normal Vite config remain unchanged. Frontend `dist/` remains a generated ignored build output.

Existing unrelated project changes and local data are not part of this integration report.

## Verification

- The wheel built with `pip wheel . --no-deps --no-build-isolation` contains exactly one component manifest plus `component.js`, the dashboard JS/CSS, favicon, all fonts, and license files. Streamlit 1.68.0's `scan_component_manifests()` finds one matching component and resolves the asset root correctly after `pip install -e .`.
- Full Python suite: `164 passed, 2 skipped, 1 warning in 38.91s` after the packaging test update. The warning is Rasterio's expected `NotGeoreferencedWarning` from a synthetic invalid-transform test.
- Frontend Node suite: `89 passed, 0 failed`.
- Standalone frontend production build: `npm run build` succeeded. Vite reported an existing dynamic/static import chunk warning and a large bundle warning; neither prevented the build.
- Streamlit component build: `npm run build:streamlit` succeeded. Its generated CSS uses relative font references and neither bundle includes `/app/static/sentinel_dashboard/`.
- Streamlit `AppTest` mounted the component with zero app exceptions. A direct live browser inspection of the current public deployment still shows the old dynamic import failure and the old `/app/static/sentinel_dashboard/dashboard.js` URL. The local files have not been pushed or deployed, so that public result is expected and remains unchanged.
- A local Streamlit and API process announced startup, but the browser and shell could not connect to the local ports (`ERR_CONNECTION_TIMED_OUT` / connection timeout). Navigation, upload selection, map rendering, actual inference, evaluation display, downloads, browser console behavior, and hosted visual fidelity remain **unverified** after the fix.

## Launch

Install Python requirements from the project root. This installs the local component package and its manifest:

```powershell
python -m pip install -r requirements.txt
```

Build the component assets once before launching locally or before committing the package assets:

```powershell
cd frontend
npm ci
npm run build:streamlit
cd ..
```

For local backend inference, start the existing API in one terminal:

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Then launch the Streamlit host in another terminal:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

For a non-default API address, set `DSEN2_API_BASE_URL` before launching Streamlit. The FastAPI process must be reachable from the user's browser because the React client sends the source TIFFs directly to that API.

## Remaining limits

1. The public Community Cloud app has not been updated because this task's pasted instructions end mid-sentence in the dependency section; no commit or deployment was made. A new deployment will be needed before confirming that its package installation serves the component assets correctly.
2. Browser E2E verification after the fix is outstanding because this environment could not reach the locally launched ports. In particular, a full real-checkpoint upload/reconstruction/export was not performed through the hosted React UI in this integration pass.
3. The existing API is a local integration service with in-memory run/job state. Its deployment documentation expects a size-limited proxy and production authentication; do not expose it publicly as-is.
4. Host events are informational session state only. Core processing does not depend on them; the React application communicates directly with FastAPI for authoritative workflows.
5. The Streamlit host loads the packaged React UI, but visual fidelity and interactive behavior still require browser review after deployment.
