# Python Backend Integration

## Architecture

The React frontend's existing `frontend/src/services/pythonBackend.js` calls an HTTP facade. The project now provides that facade in `src/api/main.py` using FastAPI. The API is a thin transport layer: it calls `src.app_services.validation`, `src.app_services.inference_service`, and `src.app_services.export_service`; the DSen2-CR model, checkpoint mapping, geospatial aligner, normalization, patch extraction, reconstruction, and metric code remain in their existing modules.

The existing Streamlit entry point remains available as a separate minimal shell. It is not used by the React frontend and does not become a second model implementation.

## Supported inference input

- Exactly 13 separate single-band TIFF/GeoTIFF files, declared in this order: `B01, B02, B03, B04, B05, B06, B07, B08, B8A, B09, B10, B11, B12`.
- The API preserves the order of `manifest.bandOrder` and maps each `band_Bxx` multipart field to the corresponding ordered path. It rejects an incorrect declared order and multiband rasters.
- A cloud-free reference is not part of inference. A cloud mask is also optional and is never synthesized or passed into this no-SAR model.
- If no reference raster is supplied, every input band must already share exactly the same known CRS, affine transform, width, and height. That actual input grid becomes the output grid. The API does not select a guessed target resolution.
- Numeric input values pass through the existing `preprocess_dsen2_cr_optical` transformation: float32, clip to 0–10,000, divide by 2,000. Output scaling is the existing inverse scale. Clipping is explicit through `DSEN2_OUTPUT_CLIPPING` and defaults to `none`.
- Input filenames and a user-declared manifest establish the requested channel mapping, but they do not independently prove pixel-content band identity. Reliable band labels, signed source manifests, or trusted product metadata are still needed to authenticate content. This matters for unlabeled single-band files.

## HTTP routes

All routes are rooted at the service origin. The routes and JSON envelope match the existing optional frontend facade.

| Route | Purpose |
| --- | --- |
| `GET /health` or `GET /v1/status` | Service, configured checkpoint availability, band order, patch size. Does not load weights. |
| `POST /v1/scenes` | Receive manifest and exactly 13 ordered TIFF files. Returns a server-generated scene ID. |
| `POST /v1/scenes/{sceneId}/validation` | Asynchronous job validating CRS, affine transform, dimensions, file readability, and one-band-per-file contract. |
| `POST /v1/scenes/{sceneId}/preprocessing` | Asynchronous job invoking the existing no-reference/no-mask preprocessing path. |
| `POST /v1/reconstructions` | Asynchronous job loading the local checkpoint if needed, running inference, stitching patches, and writing a real 13-band GeoTIFF. |
| `GET /v1/jobs/{jobId}` | Poll the actual job state. |
| `GET /v1/artifacts/{artifactId}/download` | Stream the actual GeoTIFF bytes. |
| `POST /v1/reconstructions/{runId}/exports` | Create a separate GeoTIFF export from a completed run. |
| `POST /v1/reconstructions/{runId}/evaluation` | Optional multipart reference/mask evaluation; these files are not inference inputs. |

The evaluation route reports unavailable metrics when no reference is supplied. With a reference, it requires an explicit canonical JSON `band_order`, `reference_units`, `reference_relationship`, positive `data_range`, and caller-confirmed `reference_scale`, `reference_offset`, `output_scale`, and `output_offset` (common values are computed as `array * scale + offset`). CRS, affine transform, dimensions, and pixel grid must exactly match the output. A supplied mask must be one-band, exactly grid-matched, and explicitly use `0=clear, 1=cloudy`; `mask_provenance` must be supplied, nodata is rejected, and nodata is never mapped to clear. These are caller declarations, not authenticated provenance. If the reference is from a different acquisition date, pixelwise metrics describe comparison to that temporal reference, not simultaneous ground truth. The React frontend currently evaluates locally and does not call this optional route.

## Configuration and launch

Install the project requirements, including the added API runtime packages, then launch from the project root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Set `frontend/.env` (or the frontend build environment) to:

```text
VITE_DSEN2_API_BASE_URL=http://127.0.0.1:8000/
```

Restart the frontend after setting the variable. The default checkpoint is `checkpoints/model_noSARcarl.hdf5`. Optional backend settings:

- `DSEN2_CHECKPOINT`: checkpoint path.
- `DSEN2_DEVICE`: PyTorch device, default `cpu`.
- `DSEN2_PATCH_SIZE`: square patch and stride, default `128`.
- `DSEN2_OUTPUT_CLIPPING`: `none` (default), `clip`, or `raise`.
- `DSEN2_API_DATA_DIR`: unique upload/run storage root, default `outputs/api_data` (ignored by Git).
- `DSEN2_MAX_UPLOAD_BYTES`, `DSEN2_MAX_TOTAL_UPLOAD_BYTES`, `DSEN2_MAX_PIXELS`: file, request, and raster-size limits.
- `DSEN2_FRONTEND_ORIGIN`: exact CORS origin, default `http://localhost:3000` (the Vite dev port configured in `frontend/package.json`).

Run locally bound to loopback until authentication, rate limits, retention, reverse-proxy body limits, HTTPS, and deployment-specific CORS have been configured. Do not expose this unauthenticated development facade publicly.

## Operational limitations

- Scene/job/run registries are in memory. Restarting the process loses IDs, and deployment must use one worker. This is a local integration foundation, not a durable queue or multi-worker production service.
- Uploads and outputs use unique paths; output is not written over the original samples or baseline predictions. There is no automatic retention/expiry policy yet.
- The configured default patch size is an operational setting, not a claim about every source dataset's acquisition or training patch size. It can be changed by environment variable.
- The API only handles separate single-band GeoTIFF inputs. Multiband upload adapters and JP2 decoding are not implemented.
- A successful geometry check cannot prove channel identity when source files lack trustworthy band labels. It also cannot recover missing acquisition dates or validate that a clear reference is simultaneous truth.
- Cancellation and durable idempotency across process restarts are not implemented. Idempotency keys are cached in process memory only.
- The local `data/whus2_cr/sample_001/` exists and contains finite `[512,512,13]` float32 cloudy/reference arrays and a `[512,512]` uint8 mask. Its preparation report documents a 10-day acquisition gap, 10 m EPSG:32637 grid, canonical order, and mask limitations. The API accepts TIFF uploads, not these `.npy` arrays or raw `.SAFE` products, and FastAPI could not be installed in this network-restricted environment; no real-sample HTTP run was performed.
