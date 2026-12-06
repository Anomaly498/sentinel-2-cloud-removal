# React Dashboard Hosted by Streamlit

**Date:** 2026-12-06  
**Host command:** `streamlit run app.py`  
**Scope:** Host the canonical `frontend/` React dashboard using Streamlit Components v2 and connect it to the existing FastAPI services. The React source and standalone Vite workflow remain available.

## Architecture

- `app.py` is a lightweight Streamlit host. It reads `DSEN2_API_BASE_URL` (default `http://127.0.0.1:8000/`), checks `/v1/status`, and passes only the public API URL, checkpoint readiness and required band order to the component.
- `src/streamlit_component.py` registers the Components v2 renderer, serves the generated bundle from Streamlit static serving, and accepts bounded JSON UI events. Raster files and arrays do not cross this component-state channel.
- `frontend/src/streamlit.jsx` mounts the existing `App.jsx` and its CSS, Leaflet CSS, fonts and React components. `frontend/vite.streamlit.config.js` creates a dedicated component bundle under the ignored `static/sentinel_dashboard/` directory. The canonical Vite configuration is unchanged.
- The original browser `File` objects are uploaded as multipart TIFF files through `frontend/src/services/pythonBackend.js` to the existing `src/api/main.py` endpoints. Python remains authoritative for raster validation, preprocessing, inference, reconstruction, evaluation and export.
- Evaluation now uses the existing Python endpoint and `src/app_services/evaluation_service.py`. The API adapter returns the report structure consumed by the existing React evaluation UI. Cloud scoring is requested only for a user-confirmed mask; the selected cloudy label (1 or 255) is explicit and normalized by the API after validation.

## Runtime and data boundaries

The reconstruction workflow still requires exactly 13 separate single-band optical TIFFs in `B01, B02, B03, B04, B05, B06, B07, B08, B8A, B09, B10, B11, B12` order. Reference imagery is optional and used only for evaluation. A cloud mask is optional, is not passed to the no-SAR model, and enables regional scores only when its provenance and convention are confirmed. SAR is not requested or used.

Files remain in the browser until the React API client sends them directly to FastAPI with multipart `FormData`. The Streamlit bridge is limited to small JSON status and workspace events. No credentials are embedded in the frontend bundle. CORS defaults include the usual local Streamlit origins `localhost:8501` and `127.0.0.1:8501`; deployments can set the existing API's `DSEN2_FRONTEND_ORIGIN` to a comma-separated list containing the actual Streamlit origin.

## Files involved in this integration

- Added `frontend/src/streamlit.jsx`, `frontend/src/streamlitBridge.js`, `frontend/vite.streamlit.config.js`, and `src/streamlit_component.py`.
- Updated `app.py`, `frontend/package.json`, frontend runtime configuration and Python evaluation client/service/API integration, plus focused tests.
- Generated `static/sentinel_dashboard/` and frontend `dist/` outputs are build artifacts and ignored by Git.

Existing unrelated project changes and local data are not part of this integration report.

## Verification

- Focused backend tests: `8 passed, 1 skipped` (`tests/test_api.py tests/test_app_services.py`).
- Full Python suite: `163 passed, 2 skipped, 1 warning in 42.02s`. The warning is Rasterio's expected `NotGeoreferencedWarning` from a synthetic invalid-transform test.
- Frontend Node suite: `89 passed, 0 failed`.
- Standalone frontend production build: `npm run build` succeeded. Vite reported an existing dynamic/static import chunk warning and a large bundle warning; neither prevented the build.
- Streamlit component build: `npm run build:streamlit` succeeded, producing the JavaScript and CSS used by the host.
- Streamlit `AppTest` mounted the component with zero app exceptions. A CSS path-classification issue found during this check was corrected, and the host was tested again successfully.
- FastAPI and Streamlit startup commands both announced successful startup. A live browser check could not be completed: the browser reported `net::ERR_CONNECTION_TIMED_OUT` for the locally started Streamlit port, and direct local HTTP requests from the shell could not connect to the server ports. Therefore navigation, upload selection, map rendering, actual inference, evaluation display, downloads, console output and visual fidelity in the hosted browser remain **unverified**. Automated frontend and API tests do not substitute for that browser check.

## Launch

From the project root, start the existing API in one terminal:

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Then launch the Streamlit host in another terminal:

```powershell
cd frontend
npm run build:streamlit
cd ..
.\.venv\Scripts\python.exe -m streamlit run app.py
```

For a non-default API address, set `DSEN2_API_BASE_URL` before launching Streamlit. The FastAPI process must be reachable from the user's browser because the React client sends the source TIFFs directly to that API.

## Remaining limits

1. Browser E2E verification is outstanding because this environment could not reach the locally launched ports. In particular, a full real-checkpoint upload/reconstruction/export was not performed through the hosted React UI in this integration pass.
2. The existing API is a local integration service with in-memory run/job state. Its deployment documentation expects a size-limited proxy and production authentication; do not expose it publicly as-is.
3. Host events are informational session state only. Core processing does not depend on them; the React application communicates directly with FastAPI for authoritative workflows.
4. Component CSS and the 2 MB JavaScript bundle load as static assets. The standalone React page remains independently available through Vite, but the full visual fidelity of the hosted embedding still requires browser review.
