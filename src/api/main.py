"""FastAPI facade over the existing Sentinel-2 preprocessing and inference.

This service is intended to run behind an authenticated, size-limited
deployment proxy. The in-memory scene/job registries require one application
process and are suitable for local integration, not a multi-worker production
deployment. Model, preprocessing, reconstruction, evaluation and export
algorithms remain in their existing project modules.
"""

from __future__ import annotations

import json
import hmac
import os
import shutil
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from threading import Event, Lock, Thread
from typing import Any, Callable

import numpy as np
import rasterio
from fastapi import BackgroundTasks, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from starlette.datastructures import UploadFile as StarletteUploadFile
from rasterio.transform import Affine

from src.app_services.evaluation_service import evaluate_reconstruction_report
from src.app_services.export_service import export_reconstruction
from src.app_services.inference_service import (
    preprocess_for_inference,
    run_preprocessed_inference,
)
from src.app_services.validation import (
    inspect_raster_metadata,
    validate_band_order,
    validate_preprocessing_inputs,
)
from src.inference.dsen2_cr_adapter import (
    DEFAULT_DSEN2_CR_CHECKPOINT,
    load_dsen2_cr_model,
)
from src.preprocessing.dsen2_cr_input import DSEN2_CR_BAND_ORDER
from src.preprocessing.pipeline import PreprocessingConfig


CHECKPOINT = "model_noSARcarl.hdf5"
DATA_ROOT = Path(os.environ.get("DSEN2_API_DATA_DIR", "outputs/api_data")).resolve()
CHECKPOINT_PATH = Path(os.environ.get("DSEN2_CHECKPOINT", str(DEFAULT_DSEN2_CR_CHECKPOINT)))
PATCH_SIZE = int(os.environ.get("DSEN2_PATCH_SIZE", "128"))
MAX_WIDTH = min(512, int(os.environ.get("DSEN2_MAX_WIDTH", "512")))
MAX_HEIGHT = min(512, int(os.environ.get("DSEN2_MAX_HEIGHT", "512")))
MAX_PIXELS = min(262144, int(os.environ.get("DSEN2_MAX_PIXELS", "262144")))
MAX_FILE_BYTES = min(
    20 * 1024 * 1024,
    int(os.environ.get("DSEN2_MAX_UPLOAD_BYTES", str(20 * 1024 * 1024)))
)
MAX_TOTAL_BYTES = min(32 * 1024 * 1024, int(os.environ.get("DSEN2_MAX_TOTAL_UPLOAD_BYTES", str(32 * 1024 * 1024))))
DATA_TTL_SECONDS = int(os.environ.get("DSEN2_DATA_TTL_SECONDS", str(6 * 60 * 60)))
DEMO_TOKEN = os.environ.get("DEMO_TOKEN", "").strip()
FRONTEND_ORIGINS = [
    origin.strip()
    for origin in os.environ.get(
        "DSEN2_FRONTEND_ORIGIN",
        "http://localhost:3000,http://127.0.0.1:3000,http://localhost:8501,http://127.0.0.1:8501",
    ).split(",")
    if origin.strip()
]

app = FastAPI(title="Sentinel-2 Cloud Reconstruction API", version="1.0.0")

_lock = Lock()
_reconstruction_lock = Lock()
_cleanup_lock = Lock()
_cleanup_stop = Event()
_cleanup_thread: Thread | None = None
_job_created_at: dict[str, float] = {}
_idempotency_created_at: dict[str, float] = {}
_last_cleanup_monotonic = 0.0
_scenes: dict[str, dict[str, Any]] = {}
_preprocessed: dict[str, Any] = {}
_runs: dict[str, dict[str, Any]] = {}
_jobs: dict[str, dict[str, Any]] = {}
_idempotency: dict[str, dict[str, Any]] = {}
_loaded_model: Any = None
_loaded_checkpoint: str | None = None


def _cleanup_loop() -> None:
    """Run TTL cleanup periodically even when the API receives no requests."""
    while not _cleanup_stop.wait(60):
        cleanup_expired_data(force=True)


@app.on_event("startup")
def start_ttl_cleanup() -> None:
    """Sweep stale files at startup and start the single-process cleanup loop."""
    global _cleanup_thread
    _cleanup_stop.clear()
    cleanup_expired_data(force=True)
    if _cleanup_thread is None or not _cleanup_thread.is_alive():
        _cleanup_thread = Thread(target=_cleanup_loop, name="api-data-ttl-cleanup", daemon=True)
        _cleanup_thread.start()


@app.on_event("shutdown")
def stop_ttl_cleanup() -> None:
    """Stop the TTL cleanup loop during orderly application shutdown."""
    _cleanup_stop.set()
    if _cleanup_thread is not None:
        _cleanup_thread.join(timeout=2)


class ApiFailure(Exception):
    """An input or processing failure safe to return as a structured response."""

    def __init__(self, code: str, message: str, status_code: int = 422):
        self.code = code
        self.message = message
        self.status_code = status_code


@app.middleware("http")
async def authenticate_and_cleanup(request: Request, call_next: Callable[..., Any]):
    """Authenticate protected API routes and periodically expire demo data."""
    path = request.url.path
    if DEMO_TOKEN and path.startswith("/v1/") and path != "/v1/status" and request.method != "OPTIONS":
        expected = f"Bearer {DEMO_TOKEN}"
        supplied = request.headers.get("Authorization", "")
        if not hmac.compare_digest(supplied.encode("utf-8"), expected.encode("utf-8")):
            return JSONResponse(
                status_code=401,
                content={"error": {"code": "AUTH_REQUIRED", "message": "A valid demo token is required."}},
                headers={"WWW-Authenticate": "Bearer"},
            )
    if path.startswith("/v1/") or path == "/health":
        cleanup_expired_data()
    return await call_next(request)


# Register CORS after the auth middleware so browser clients receive CORS
# headers on 401/429 responses as well as successful responses.
app.add_middleware(
    CORSMiddleware,
    allow_origins=FRONTEND_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Idempotency-Key", "Authorization"],
)


def _remove_data_path(path: Path) -> bool:
    """Remove a path only when its resolved location is below DATA_ROOT."""
    root = DATA_ROOT.resolve()
    candidate = path.resolve()
    try:
        candidate.relative_to(root)
    except ValueError:
        return False
    if candidate == root or not candidate.exists():
        return False
    try:
        if candidate.is_dir():
            shutil.rmtree(candidate)
        else:
            candidate.unlink()
    except OSError:
        # A file may be in use by a response or temporarily inaccessible;
        # leave it for the next TTL sweep instead of killing the sweeper.
        return False
    return True


def cleanup_expired_data(*, now: float | None = None, force: bool = False) -> None:
    """Expire old scenes, outputs and registry state without touching active jobs.

    Deletion is confined to resolved paths below ``DATA_ROOT``. The periodic
    middleware call is throttled; tests and administrative maintenance can
    request an immediate pass with ``force=True``.
    """
    global _last_cleanup_monotonic
    current = time.time() if now is None else float(now)
    monotonic_now = time.monotonic()
    with _cleanup_lock:
        if not force and monotonic_now - _last_cleanup_monotonic < 60:
            return
        _last_cleanup_monotonic = monotonic_now
        cutoff = current - DATA_TTL_SECONDS
        with _lock:
            active_scene_ids = {
                str(job.get("sceneId")) for job in _jobs.values()
                if job.get("status") in {"pending", "running"}
            }
            expired_scene_ids = [
                scene_id for scene_id, scene in _scenes.items()
                if float(scene.get("lastActivity", scene.get("createdAt", current))) < cutoff
                and scene_id not in active_scene_ids
            ]
            expired_run_ids = [
                run_id for run_id, run in _runs.items()
                if (float(run.get("lastActivity", run.get("createdAt", current))) < cutoff
                    or run.get("sceneId") in expired_scene_ids)
                and run.get("sceneId") not in active_scene_ids
            ]
            for scene_id in expired_scene_ids:
                scene = _scenes.pop(scene_id)
                preprocessing_id = scene.get("preprocessingId")
                if preprocessing_id:
                    _preprocessed.pop(preprocessing_id, None)
                _remove_data_path(Path(scene["directory"]))
            for run_id in expired_run_ids:
                run = _runs.pop(run_id)
                _remove_data_path(Path(run["path"]).parent)
            for job_id, job in list(_jobs.items()):
                if (job.get("status") not in {"pending", "running"}
                        and _job_created_at.get(job_id, current) < cutoff):
                    _jobs.pop(job_id, None)
                    _job_created_at.pop(job_id, None)
            for key, cached in list(_idempotency.items()):
                scene_id = cached.get("sceneId")
                job_id = cached.get("jobId")
                stale_scene = bool(scene_id and scene_id not in _scenes)
                stale_job = bool(job_id and job_id not in _jobs)
                if (stale_scene or stale_job
                        or _idempotency_created_at.get(key, current) < cutoff):
                    _idempotency.pop(key, None)
                    _idempotency_created_at.pop(key, None)

            # Remove old crash leftovers and old evaluation directories that
            # have no live registry entry. Fresh uploads cannot match the TTL.
            live_scene_dirs = {Path(item["directory"]).resolve() for item in _scenes.values()}
            live_run_dirs = {Path(item["path"]).parent.resolve() for item in _runs.values()}
            for folder, live_paths in ((DATA_ROOT / "scenes", live_scene_dirs),
                                       (DATA_ROOT / "runs", live_run_dirs),
                                       (DATA_ROOT / "evaluations", set())):
                if not folder.is_dir():
                    continue
                try:
                    children = list(folder.iterdir())
                except OSError:
                    continue
                for child in children:
                    if child.resolve() in live_paths:
                        continue
                    try:
                        if child.stat().st_mtime < cutoff:
                            _remove_data_path(child)
                    except FileNotFoundError:
                        continue


@app.exception_handler(ApiFailure)
async def handle_api_failure(_: Request, exc: ApiFailure) -> JSONResponse:
    """Return errors in the shape consumed by the frontend HTTP client."""
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": {"code": exc.code, "message": exc.message}},
    )


def _identity(checkpoint: str, client_scene_id: str, scene_id: str) -> dict[str, str]:
    return {
        "checkpoint": checkpoint,
        "clientSceneId": client_scene_id,
        "sceneId": scene_id,
    }


def _check_checkpoint(value: object) -> None:
    if value != CHECKPOINT:
        raise ApiFailure("INVALID_CHECKPOINT", f"Only the configured no-SAR checkpoint {CHECKPOINT} is supported.")


def _scene(scene_id: str, client_scene_id: str) -> dict[str, Any]:
    value = _scenes.get(scene_id)
    if value is None or value["clientSceneId"] != client_scene_id:
        raise ApiFailure("SCENE_NOT_FOUND", "Scene was not found or does not match the active client scene.", 404)
    value["lastActivity"] = time.time()
    return value


def _touch_run(run: dict[str, Any]) -> None:
    """Refresh the artifact and its source upload as one retained sample."""
    touched = time.time()
    run["lastActivity"] = touched
    scene = _scenes.get(run.get("sceneId"))
    if scene is not None:
        scene["lastActivity"] = touched


def _config(paths: tuple[Path, ...]) -> PreprocessingConfig:
    """Build the explicit no-reference, no-mask optical preprocessing config."""
    return PreprocessingConfig(
        band_paths=paths,
        reference_raster=None,
        cloud_mask_path=None,
        data_min=None,
        data_max=None,
        patch_height=PATCH_SIZE,
        patch_width=PATCH_SIZE,
        stride=PATCH_SIZE,
        cloudy_value=1,
        clear_value=0,
        cloud_mask_nodata_as=None,
        normalization_profile="dsen2_cr",
        band_names=DSEN2_CR_BAND_ORDER,
    )


def _active_model() -> Any:
    """Load and cache the unchanged pretrained model on the configured device."""
    global _loaded_model, _loaded_checkpoint
    checkpoint = str(CHECKPOINT_PATH.resolve())
    if not CHECKPOINT_PATH.is_file():
        raise ApiFailure("CHECKPOINT_UNAVAILABLE", f"Configured checkpoint is missing: {CHECKPOINT_PATH}", 503)
    if _loaded_model is None or _loaded_checkpoint != checkpoint:
        try:
            _loaded_model = load_dsen2_cr_model(
                CHECKPOINT_PATH, device=os.environ.get("DSEN2_DEVICE", "cpu")
            )
        except Exception as exc:
            raise ApiFailure("CHECKPOINT_LOAD_FAILED", f"Could not load configured checkpoint: {exc}", 503) from exc
        _loaded_checkpoint = checkpoint
    return _loaded_model


def _job_envelope(job_id: str) -> dict[str, Any]:
    return dict(_jobs[job_id])


def _run_background_job(job_id: str, operation: Callable[[], dict[str, Any]]) -> None:
    """Execute one actual operation and retain its final status for polling."""
    with _lock:
        _jobs[job_id]["status"] = "running"
    try:
        result = operation()
    except ApiFailure as exc:
        with _lock:
            _jobs[job_id].update(status="failed", error={"code": exc.code, "message": exc.message})
    except Exception as exc:  # Convert processing errors to explicit failed jobs.
        with _lock:
            _jobs[job_id].update(
                status="failed",
                error={"code": "PROCESSING_FAILED", "message": str(exc)},
            )
    else:
        with _lock:
            _jobs[job_id].update(status="succeeded", result=result)


def _submit_job(
    background: BackgroundTasks,
    *,
    stage: str,
    identity: dict[str, str],
    operation: Callable[[], dict[str, Any]],
    idempotency_key: str | None,
) -> JSONResponse:
    """Create a pollable job envelope and schedule its real work."""
    if idempotency_key and idempotency_key in _idempotency:
        cached = _idempotency[idempotency_key]
        if cached.get("stage") != stage or cached.get("sceneId") != identity["sceneId"]:
            raise ApiFailure("IDEMPOTENCY_CONFLICT", "Idempotency-Key was already used for another operation.", 409)
        return JSONResponse(status_code=202, content=cached)
    job_id = uuid.uuid4().hex
    envelope = {
        "jobId": job_id,
        **identity,
        "stage": stage,
        "status": "pending",
        "message": f"{stage.capitalize()} queued.",
    }
    with _lock:
        _jobs[job_id] = envelope
        _job_created_at[job_id] = time.time()
        if idempotency_key:
            _idempotency[idempotency_key] = dict(envelope)
            _idempotency_created_at[idempotency_key] = time.time()
    background.add_task(_run_background_job, job_id, operation)
    return JSONResponse(status_code=202, content=envelope)


@app.get("/health")
@app.get("/v1/status")
def health() -> dict[str, Any]:
    """Report service and local checkpoint availability without loading weights."""
    return {
        "status": "ok",
        "checkpoint": CHECKPOINT,
        "checkpointAvailable": CHECKPOINT_PATH.is_file(),
        "model": "DSen2-CR no-SAR",
        "inputChannels": 13,
        "bandOrder": list(DSEN2_CR_BAND_ORDER),
        "patchSize": PATCH_SIZE,
        "demoTokenRequired": bool(DEMO_TOKEN),
    }


@app.post("/v1/scenes")
async def upload_scene(request: Request) -> dict[str, Any]:
    """Store exactly 13 ordered single-band TIFF uploads under a new ID."""
    content_length = request.headers.get("Content-Length")
    if content_length is not None:
        try:
            if int(content_length) > MAX_TOTAL_BYTES + 2 * 1024 * 1024:
                raise ApiFailure("UPLOAD_TOO_LARGE", "Request exceeds the configured total upload limit.", 413)
        except ValueError as exc:
            raise ApiFailure("INVALID_CONTENT_LENGTH", "Content-Length header is invalid.") from exc
    form = await request.form()
    try:
        manifest = json.loads(str(form.get("manifest", "")))
    except json.JSONDecodeError as exc:
        raise ApiFailure("INVALID_MANIFEST", "manifest must contain valid JSON.") from exc
    if not isinstance(manifest, dict):
        raise ApiFailure("INVALID_MANIFEST", "manifest must be a JSON object.")
    checkpoint = manifest.get("checkpoint")
    client_id = manifest.get("clientSceneId")
    _check_checkpoint(checkpoint)
    if not isinstance(client_id, str) or not client_id.strip():
        raise ApiFailure("INVALID_SCENE_ID", "manifest.clientSceneId must be a non-empty string.")
    try:
        band_order = validate_band_order(manifest.get("bandOrder", ()))
    except (TypeError, ValueError) as exc:
        raise ApiFailure("INVALID_BAND_ORDER", str(exc)) from exc
    expected_fields = {"manifest", *(f"band_{band}" for band in band_order)}
    if set(form.keys()) != expected_fields:
        raise ApiFailure("INVALID_UPLOAD_FIELDS", "Upload must contain manifest and exactly one field for each of the 13 optical bands; SAR and unknown fields are not accepted.")
    idempotency_key = request.headers.get("Idempotency-Key")
    if idempotency_key and idempotency_key in _idempotency:
        cached = _idempotency[idempotency_key]
        if cached.get("clientSceneId") != client_id or cached.get("checkpoint") != checkpoint:
            raise ApiFailure("IDEMPOTENCY_CONFLICT", "Idempotency-Key was already used for a different upload.", 409)
        return cached
    scene_id = uuid.uuid4().hex
    directory = DATA_ROOT / "scenes" / scene_id
    directory.mkdir(parents=True, exist_ok=False)
    paths: list[Path] = []
    total = 0
    try:
        for band in band_order:
            field_values = form.getlist(f"band_{band}")
            if len(field_values) != 1 or not isinstance(field_values[0], StarletteUploadFile):
                raise ApiFailure("MISSING_BAND", f"Missing upload field band_{band}.")
            item = field_values[0]
            suffix = Path(item.filename or "").suffix.lower()
            if suffix not in {".tif", ".tiff"}:
                raise ApiFailure("UNSUPPORTED_FILE", f"band_{band} must be a TIFF/GeoTIFF file.")
            destination = directory / f"{band}{suffix}"
            size = 0
            with destination.open("wb") as output:
                while chunk := await item.read(1024 * 1024):
                    size += len(chunk)
                    total += len(chunk)
                    if size > MAX_FILE_BYTES or total > MAX_TOTAL_BYTES:
                        raise ApiFailure("UPLOAD_TOO_LARGE", "Upload exceeded the configured per-file or total size limit.", 413)
                    output.write(chunk)
            if size == 0:
                raise ApiFailure("EMPTY_FILE", f"band_{band} is empty.")
            try:
                raster_info = inspect_raster_metadata(destination)
            except Exception as exc:
                raise ApiFailure("INVALID_RASTER", f"band_{band} is not a readable raster: {exc}") from exc
            if (raster_info.width > MAX_WIDTH or raster_info.height > MAX_HEIGHT
                    or raster_info.width * raster_info.height > MAX_PIXELS):
                raise ApiFailure(
                    "RASTER_TOO_LARGE",
                    f"Each uploaded band must be at most {MAX_WIDTH}x{MAX_HEIGHT} and {MAX_PIXELS:,} pixels.",
                    413,
                )
            if raster_info.band_count != 1:
                raise ApiFailure("INVALID_RASTER", f"band_{band} must be single-band.")
            paths.append(destination)
        _scenes[scene_id] = {
            "clientSceneId": client_id,
            "checkpoint": checkpoint,
            "bandOrder": band_order,
            "paths": tuple(paths),
            "directory": directory,
            "preprocessingId": None,
            "createdAt": time.time(),
            "lastActivity": time.time(),
        }
    except Exception:
        shutil.rmtree(directory, ignore_errors=True)
        raise
    receipt = {
        "status": "succeeded",
        **_identity(checkpoint, client_id, scene_id),
        "bandOrder": list(band_order),
    }
    if idempotency_key:
        _idempotency[idempotency_key] = dict(receipt)
        _idempotency_created_at[idempotency_key] = time.time()
    return receipt


@app.post("/v1/scenes/{scene_id}/validation")
def validate_scene(
    scene_id: str,
    payload: dict[str, Any],
    background: BackgroundTasks,
    request: Request,
) -> JSONResponse:
    """Check band declarations and actual raster readability/grid metadata."""
    checkpoint, client_id = payload.get("checkpoint"), payload.get("clientSceneId")
    _check_checkpoint(checkpoint)
    scene = _scene(scene_id, client_id)
    identity = _identity(checkpoint, client_id, scene_id)

    def operation() -> dict[str, Any]:
        config = _config(scene["paths"])
        inspected = validate_preprocessing_inputs(config)
        if any(
            info.width > MAX_WIDTH or info.height > MAX_HEIGHT
            or info.width * info.height > MAX_PIXELS
            for info in inspected[:13]
        ):
            raise ApiFailure(
                "RASTER_TOO_LARGE",
                f"Raster exceeds the configured {MAX_WIDTH}x{MAX_HEIGHT} dimensions or {MAX_PIXELS:,}-pixel limit; prepare a smaller tile.",
                413,
            )
        for index, path in enumerate(scene["paths"]):
            info = inspect_raster_metadata(path)
            if info.band_count != 1:
                raise ApiFailure("INVALID_RASTER", f"{DSEN2_CR_BAND_ORDER[index]} must be a single-band raster.")
        return {"valid": True}

    return _submit_job(background, stage="validation", identity=identity, operation=operation,
                       idempotency_key=request.headers.get("Idempotency-Key"))


@app.post("/v1/scenes/{scene_id}/preprocessing")
def preprocess_scene(
    scene_id: str,
    payload: dict[str, Any],
    background: BackgroundTasks,
    request: Request,
) -> JSONResponse:
    """Call the established DSen2-CR geospatial preprocessing pipeline."""
    checkpoint, client_id = payload.get("checkpoint"), payload.get("clientSceneId")
    _check_checkpoint(checkpoint)
    scene = _scene(scene_id, client_id)
    identity = _identity(checkpoint, client_id, scene_id)

    def operation() -> dict[str, Any]:
        sample = preprocess_for_inference(_config(scene["paths"]))
        preprocessing_id = uuid.uuid4().hex
        _preprocessed[preprocessing_id] = sample
        scene["preprocessingId"] = preprocessing_id
        scene["lastActivity"] = time.time()
        return {"preprocessingId": preprocessing_id, "bandOrder": list(DSEN2_CR_BAND_ORDER)}

    return _submit_job(background, stage="preprocessing", identity=identity, operation=operation,
                       idempotency_key=request.headers.get("Idempotency-Key"))


@app.post("/v1/reconstructions")
def reconstruct(
    payload: dict[str, Any],
    background: BackgroundTasks,
    request: Request,
) -> JSONResponse:
    """Run the existing model and write a raw-value georeferenced artifact."""
    checkpoint = payload.get("checkpoint")
    client_id, scene_id = payload.get("clientSceneId"), payload.get("sceneId")
    preprocessing_id = payload.get("preprocessingId")
    _check_checkpoint(checkpoint)
    scene = _scene(scene_id, client_id)
    sample = _preprocessed.get(preprocessing_id)
    if sample is None or scene.get("preprocessingId") != preprocessing_id:
        raise ApiFailure("PREPROCESSING_NOT_FOUND", "A valid preprocessing receipt for this scene is required.")
    identity = _identity(checkpoint, client_id, scene_id)

    idempotency_key = request.headers.get("Idempotency-Key")
    reservation_held = False
    if not (idempotency_key and idempotency_key in _idempotency):
        if not _reconstruction_lock.acquire(blocking=False):
            raise ApiFailure("RECONSTRUCTION_BUSY", "Another reconstruction is running. Please retry shortly.", 429)
        reservation_held = True

    def release_reservation() -> None:
        nonlocal reservation_held
        if reservation_held:
            reservation_held = False
            _reconstruction_lock.release()

    def operation() -> dict[str, Any]:
        try:
            reconstructed = run_preprocessed_inference(sample, model=_active_model(), batch_size=1)
            run_id = uuid.uuid4().hex
            run_dir = DATA_ROOT / "runs" / run_id
            run_dir.mkdir(parents=True, exist_ok=False)
            output_path = run_dir / "reconstruction.tif"
            clipping = os.environ.get("DSEN2_OUTPUT_CLIPPING", "none")
            exported = export_reconstruction(reconstructed, output_path, clipping=clipping, dtype="float32")
            with rasterio.open(exported.path) as dataset:
                artifact_id = uuid.uuid4().hex
                artifact = {
                    "id": artifact_id,
                    "runId": run_id,
                    "filename": output_path.name,
                    "downloadPath": f"v1/artifacts/{artifact_id}/download",
                    "width": dataset.width,
                    "height": dataset.height,
                    "bands": dataset.count,
                    "crs": dataset.crs.to_string() if dataset.crs else None,
                    "bandOrder": list(DSEN2_CR_BAND_ORDER),
                }
            _runs[run_id] = {"sceneId": scene_id, "clientSceneId": client_id,
                             "path": output_path, "artifact": artifact,
                             "sample": sample, "reconstructed": reconstructed,
                             "createdAt": time.time(), "lastActivity": time.time()}
            scene["lastActivity"] = time.time()
            return {"runId": run_id, "artifact": artifact}
        finally:
            release_reservation()

    try:
        response = _submit_job(background, stage="inference", identity=identity, operation=operation,
                               idempotency_key=idempotency_key)
    except Exception:
        release_reservation()
        raise
    return response


@app.get("/v1/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    """Return the latest actual state of a previously submitted operation."""
    if job_id not in _jobs:
        raise ApiFailure("JOB_NOT_FOUND", "Job was not found or expired.", 404)
    return _job_envelope(job_id)


@app.get("/v1/artifacts/{artifact_id}/download")
def download_artifact(artifact_id: str) -> FileResponse:
    """Stream the real reconstruction GeoTIFF associated with an artifact ID."""
    for run in _runs.values():
        if run["artifact"]["id"] == artifact_id and Path(run["path"]).is_file():
            _touch_run(run)
            return FileResponse(run["path"], media_type="image/tiff", filename=run["artifact"]["filename"])
        export_path = run.get("export_artifacts", {}).get(artifact_id)
        if export_path and Path(export_path).is_file():
            _touch_run(run)
            return FileResponse(export_path, media_type="image/tiff", filename=Path(export_path).name)
    raise ApiFailure("ARTIFACT_NOT_FOUND", "Artifact was not found or expired.", 404)


@app.post("/v1/reconstructions/{run_id}/exports")
def export_again(
    run_id: str,
    payload: dict[str, Any],
    background: BackgroundTasks,
    request: Request,
) -> JSONResponse:
    """Create a separate GeoTIFF export for the requested completed run."""
    checkpoint = payload.get("checkpoint")
    _check_checkpoint(checkpoint)
    client_id, scene_id = payload.get("clientSceneId"), payload.get("sceneId")
    run = _runs.get(run_id)
    if run is None or run["sceneId"] != scene_id or run["clientSceneId"] != client_id:
        raise ApiFailure("RUN_NOT_FOUND", "Completed reconstruction run was not found for this scene.", 404)
    if payload.get("format") != "GTiff":
        raise ApiFailure("UNSUPPORTED_EXPORT", "Only GeoTIFF export is supported.")
    identity = _identity(checkpoint, client_id, scene_id)

    def operation() -> dict[str, Any]:
        export_id = uuid.uuid4().hex
        output_path = Path(run["path"]).parent / f"export-{export_id}.tif"
        exported = export_reconstruction(run["reconstructed"], output_path,
                                         clipping=os.environ.get("DSEN2_OUTPUT_CLIPPING", "none"),
                                         dtype="float32")
        with rasterio.open(exported.path) as dataset:
            artifact = {
                "id": export_id, "runId": run_id, "filename": output_path.name,
                "downloadPath": f"v1/artifacts/{export_id}/download",
                "width": dataset.width, "height": dataset.height, "bands": dataset.count,
                "crs": dataset.crs.to_string() if dataset.crs else None,
                "bandOrder": list(DSEN2_CR_BAND_ORDER),
            }
        _runs[run_id]["export_path"] = output_path
        _runs[run_id]["export_artifacts"] = _runs[run_id].get("export_artifacts", {})
        _runs[run_id]["export_artifacts"][export_id] = output_path
        _touch_run(_runs[run_id])
        return {"artifact": artifact}

    return _submit_job(background, stage="export", identity=identity, operation=operation,
                       idempotency_key=request.headers.get("Idempotency-Key"))


@app.post("/v1/reconstructions/{run_id}/evaluation")
async def evaluate_run(run_id: str, request: Request) -> dict[str, Any]:
    """Optionally evaluate a completed run against separately uploaded rasters.

    ``reference`` and ``mask`` are optional multipart fields and are never
    passed to the model. A reference must be 13-band and exactly grid-matched.
    A supplied mask must use the explicitly selected 0-clear/1-or-255-cloud
    convention, be grid-matched, and contain no nodata cells. Acquisition
    relationships and provenance are caller-supplied, never inferred.
    """
    run = _runs.get(run_id)
    if run is None:
        raise ApiFailure("RUN_NOT_FOUND", "Completed reconstruction run was not found.", 404)
    _touch_run(run)
    form = await request.form()
    reference = form.get("reference")
    mask_upload = form.get("mask")
    allowed_evaluation_fields = {
        "reference", "mask", "band_order", "reference_units", "reference_relationship", "mask_provenance",
        "data_range", "cloudy_scale", "cloudy_offset", "reference_scale", "reference_offset",
        "output_scale", "output_offset", "cloud_value", "reference_id", "mask_id", "evaluation_key",
        "client_scene_id",
    }
    if set(form.keys()) - allowed_evaluation_fields:
        raise ApiFailure("INVALID_EVALUATION_FIELDS", "Evaluation request contains unsupported fields.")
    if "reference" in form and (
        len(form.getlist("reference")) != 1 or not isinstance(reference, StarletteUploadFile)
    ):
        raise ApiFailure("INVALID_REFERENCE", "reference must be a TIFF file upload.")
    if "mask" in form and (
        len(form.getlist("mask")) != 1 or not isinstance(mask_upload, StarletteUploadFile)
    ):
        raise ApiFailure("INVALID_MASK", "mask must be a TIFF file upload.")
    if isinstance(mask_upload, StarletteUploadFile) and not str(form.get("mask_provenance", "")).strip():
        raise ApiFailure("INVALID_MASK_PROVENANCE", "Supply the source and label convention for a cloud mask.")
    if not isinstance(reference, StarletteUploadFile):
        return {
            "available": False,
            "reason": "A cloud-free reference raster was not supplied; no evaluation metrics were calculated.",
            "cloudRegionMetricsAvailable": False,
        }
    if str(form.get("client_scene_id", "")) != str(run["clientSceneId"]):
        raise ApiFailure("RUN_IDENTITY_MISMATCH", "Evaluation request belongs to a different client scene.", 409)
    for field_name in ("reference_id", "mask_id", "evaluation_key"):
        if field_name in form and len(str(form.get(field_name, ""))) > 20_000:
            raise ApiFailure("INVALID_EVALUATION_FIELDS", f"{field_name} is too long.")
    evaluation_dir = DATA_ROOT / "evaluations" / uuid.uuid4().hex
    evaluation_dir.mkdir(parents=True, exist_ok=False)
    reference_path = evaluation_dir / "reference.tif"
    mask_path = evaluation_dir / "mask.tif" if isinstance(mask_upload, StarletteUploadFile) else None
    try:
        upload_pairs = [(reference, reference_path)]
        if mask_path is not None:
            upload_pairs.append((mask_upload, mask_path))
        for upload, destination in upload_pairs:
            size = 0
            with destination.open("wb") as output:
                while chunk := await upload.read(1024 * 1024):
                    size += len(chunk)
                    if size > MAX_FILE_BYTES:
                        raise ApiFailure("UPLOAD_TOO_LARGE", "Evaluation raster exceeds the configured upload limit.", 413)
                    output.write(chunk)
        with rasterio.open(run["path"]) as result_ds, rasterio.open(reference_path) as ref_ds:
            if ref_ds.count != 13:
                raise ApiFailure("INVALID_REFERENCE", "Reference must contain exactly 13 ordered optical bands.")
            try:
                validate_band_order(json.loads(str(form.get("band_order", ""))))
            except (TypeError, ValueError, json.JSONDecodeError) as exc:
                raise ApiFailure(
                    "INVALID_REFERENCE_BAND_ORDER",
                    "band_order must explicitly list the 13 canonical bands for the reference.",
                ) from exc
            if (ref_ds.crs, ref_ds.transform, ref_ds.width, ref_ds.height) != (
                result_ds.crs, result_ds.transform, result_ds.width, result_ds.height
            ):
                raise ApiFailure("GRID_MISMATCH", "Reference CRS, transform, dimensions and pixel grid must exactly match the output.")
            reference_data = ref_ds.read().astype(np.float32)
            if ref_ds.nodata is not None:
                if np.isnan(ref_ds.nodata):
                    unresolved_reference_nodata = np.isnan(reference_data).any()
                else:
                    unresolved_reference_nodata = np.any(reference_data == ref_ds.nodata)
            else:
                unresolved_reference_nodata = False
            if unresolved_reference_nodata or not np.isfinite(reference_data).all():
                raise ApiFailure("INVALID_REFERENCE", "Reference contains non-finite values or unresolved nodata.")
        with rasterio.open(run["path"]) as output_ds:
            output_data = output_ds.read().astype(np.float32)
            if output_ds.nodata is not None and np.any(output_data == output_ds.nodata):
                raise ApiFailure("INVALID_OUTPUT", "Reconstruction contains unresolved nodata values.")
        scene_record = _scenes.get(run["sceneId"])
        if scene_record is None:
            raise ApiFailure("SCENE_NOT_FOUND", "Original cloudy rasters for this run are unavailable.", 404)
        cloudy_channels: list[np.ndarray] = []
        for index, source_path in enumerate(scene_record["paths"]):
            with rasterio.open(source_path) as source_ds, rasterio.open(run["path"]) as result_ds:
                if source_ds.count != 1 or (source_ds.crs, source_ds.transform, source_ds.width, source_ds.height) != (
                    result_ds.crs, result_ds.transform, result_ds.width, result_ds.height
                ):
                    raise ApiFailure("GRID_MISMATCH", f"Cloudy input band {DSEN2_CR_BAND_ORDER[index]} does not match reconstruction grid.")
                cloudy_band = source_ds.read(1).astype(np.float32)
                if source_ds.nodata is not None:
                    has_nodata = np.isnan(cloudy_band).any() if np.isnan(source_ds.nodata) else np.any(cloudy_band == source_ds.nodata)
                    if has_nodata:
                        raise ApiFailure("INVALID_CLOUDY_INPUT", f"Cloudy band {DSEN2_CR_BAND_ORDER[index]} contains unresolved nodata.")
                if not np.isfinite(cloudy_band).all():
                    raise ApiFailure("INVALID_CLOUDY_INPUT", f"Cloudy band {DSEN2_CR_BAND_ORDER[index]} contains non-finite values.")
                cloudy_channels.append(cloudy_band)
        cloudy_data = np.stack(cloudy_channels, axis=0)
        mask_data = None
        if mask_path is not None:
            with rasterio.open(mask_path) as mask_ds, rasterio.open(run["path"]) as result_ds:
                if mask_ds.count != 1:
                    raise ApiFailure("INVALID_MASK", "Cloud mask must be single-band.")
                if (mask_ds.crs, mask_ds.transform, mask_ds.width, mask_ds.height) != (
                    result_ds.crs, result_ds.transform, result_ds.width, result_ds.height
                ):
                    raise ApiFailure("GRID_MISMATCH", "Cloud mask must exactly match the output grid.")
                mask_data = mask_ds.read(1)
                if mask_ds.nodata is not None:
                    contains_nodata = (
                        np.isnan(mask_data).any() if np.isnan(mask_ds.nodata)
                        else np.any(mask_data == mask_ds.nodata)
                    )
                    if contains_nodata:
                        raise ApiFailure("INVALID_MASK", "Cloud mask contains nodata; it cannot be treated as clear.")
                try:
                    cloud_value = int(form.get("cloud_value", "1"))
                except (TypeError, ValueError) as exc:
                    raise ApiFailure("INVALID_MASK", "cloud_value must be 1 or 255.") from exc
                if cloud_value not in (1, 255):
                    raise ApiFailure("INVALID_MASK", "cloud_value must explicitly be 1 or 255; zero means clear.")
                if mask_ds.nodata == cloud_value:
                    raise ApiFailure("INVALID_MASK", "The selected cloudy value is also the mask nodata value.")
                if not np.isin(mask_data, (0, cloud_value)).all():
                    raise ApiFailure("INVALID_MASK", f"Cloud mask must use only 0=clear and {cloud_value}=cloudy labels.")
                mask_data = (mask_data == cloud_value).astype(np.uint8)
        try:
            range_value = float(form.get("data_range"))
            cloudy_scale = float(form.get("cloudy_scale", "1"))
            cloudy_offset = float(form.get("cloudy_offset", "0"))
            reference_scale = float(form.get("reference_scale"))
            reference_offset = float(form.get("reference_offset"))
            output_scale = float(form.get("output_scale"))
            output_offset = float(form.get("output_offset"))
        except (TypeError, ValueError) as exc:
            raise ApiFailure("INVALID_CALIBRATION", "Explicit finite data range and cloudy/reference/output scales and offsets are required for evaluation.") from exc
        if (not np.isfinite([range_value, cloudy_scale, cloudy_offset, reference_scale, reference_offset, output_scale, output_offset]).all()
                or range_value <= 0 or cloudy_scale <= 0 or reference_scale <= 0 or output_scale <= 0):
            raise ApiFailure("INVALID_CALIBRATION", "Evaluation calibration values must be finite and data_range must be positive.")
        if not str(form.get("reference_units", "")).strip():
            raise ApiFailure("INVALID_REFERENCE_UNITS", "reference_units must be supplied explicitly.")
        if not str(form.get("reference_relationship", "")).strip():
            raise ApiFailure("INVALID_REFERENCE_RELATIONSHIP", "State whether the reference is simultaneous, temporal, or otherwise related; the API will not infer this.")
        cloudy_data = cloudy_data * cloudy_scale + cloudy_offset
        reference_data = reference_data * reference_scale + reference_offset
        output_data = output_data * output_scale + output_offset
        if not np.isfinite(cloudy_data).all() or not np.isfinite(reference_data).all() or not np.isfinite(output_data).all():
            raise ApiFailure("INVALID_CALIBRATION", "Explicit evaluation calibration produced non-finite values.")
        metrics = evaluate_reconstruction_report(
            cloudy_data,
            reference_data,
            output_data,
            data_range=range_value,
            band_names=DSEN2_CR_BAND_ORDER,
            cloud_mask=mask_data,
        )
        metrics = _finite_metric_json(metrics)
        mask_validation = (
            {
                "status": "validated",
                "reason": None,
                "cloudValue": int(form.get("cloud_value", "1")),
                "clearValue": 0,
                "cloudPixels": int(mask_data.sum()),
            }
            if mask_data is not None
            else {"status": "unavailable", "reason": "No pixel-level cloud mask was supplied.", "cloudPixels": 0}
        )
        client_id = str(run["clientSceneId"])
        reference_id = str(form.get("reference_id", "")) or None
        mask_id = str(form.get("mask_id", "")) or None
        report = {
            "key": str(form.get("evaluation_key", "")),
            "evaluatedAt": datetime.now(timezone.utc).isoformat(),
            "provenance": {
                "source": "python-evaluation-service",
                "checkpoint": CHECKPOINT,
                "sceneId": client_id,
                "runId": run_id,
                "referenceId": reference_id,
                "referenceName": reference.filename,
                "maskId": mask_id,
            },
            "calibration": {
                "units": str(form.get("reference_units")),
                "dataRange": range_value,
                "cloudy": {"scale": cloudy_scale, "offset": cloudy_offset},
                "reconstructed": {"scale": output_scale, "offset": output_offset},
                "reference": {"scale": reference_scale, "offset": reference_offset},
            },
            "width": int(reference_data.shape[2]),
            "height": int(reference_data.shape[1]),
            "bandOrder": list(DSEN2_CR_BAND_ORDER),
            "maskValidation": mask_validation,
            "wholeImage": _camel_scope(metrics["whole_image"]),
            "cloudRegion": _camel_scope(metrics["cloud_region"]),
        }
        return {
            "available": True,
            "referenceRelationship": str(form.get("reference_relationship")),
            "referenceUnits": str(form.get("reference_units")),
            "maskProvenance": str(form.get("mask_provenance")) if mask_data is not None else None,
            "metrics": metrics,
            "report": report,
            "cloudRegionMetricsAvailable": metrics["cloud_region_metrics_available"],
            "cloudRegionUnavailableReason": metrics["cloud_region_metrics_message"],
        }
    finally:
        shutil.rmtree(evaluation_dir, ignore_errors=True)


def _finite_metric_json(metrics: dict[str, Any]) -> dict[str, Any]:
    """Represent perfect PSNR as JSON null plus a clear status field."""
    safe = dict(metrics)
    global_metrics = dict(safe["global"])
    if isinstance(global_metrics.get("psnr"), (float, np.floating)) and not np.isfinite(global_metrics["psnr"]):
        global_metrics["psnr"] = None
        global_metrics["psnr_status"] = "perfect"
    else:
        global_metrics["psnr_status"] = "finite"
    safe["global"] = global_metrics
    for key in ("cloudy", "clear"):
        regional = safe.get(key)
        if regional is not None:
            regional = dict(regional)
            if isinstance(regional.get("psnr"), (float, np.floating)) and not np.isfinite(regional["psnr"]):
                regional["psnr"] = None
                regional["psnr_status"] = "perfect"
            else:
                regional["psnr_status"] = "finite"
            safe[key] = regional
    for scope_key in ("whole_image", "cloud_region"):
        scope = safe.get(scope_key)
        if scope is not None:
            scope = dict(scope)
            rows = [*scope.get("per_band", [])]
            if scope.get("summary") is not None:
                rows.append(scope["summary"])
            for row in rows:
                if isinstance(row.get("psnr"), (float, np.floating)) and not np.isfinite(row["psnr"]):
                    row["psnr"] = None
                    row["psnr_status"] = "perfect"
            safe[scope_key] = scope
    return safe


def _camel_scope(scope: dict[str, Any]) -> dict[str, Any]:
    """Convert Python service metric fields to the React report contract."""
    def row(item: dict[str, Any] | None) -> dict[str, Any] | None:
        if item is None:
            return None
        names = {
            "valid_band_pixels": "validBandPixels", "cloudy_mae": "cloudyMAE",
            "reconstructed_mae": "reconstructedMAE", "mae_improvement": "maeImprovement",
            "improvement_percent": "improvementPercent", "reconstructed_rmse": "reconstructedRMSE",
            "psnr_status": "psnrStatus",
        }
        return {names.get(key, key): value for key, value in item.items()}

    return {
        "scope": scope["scope"],
        "status": scope["status"],
        "reason": scope["reason"],
        "perBand": [row(item) for item in scope["per_band"]],
        "summary": row(scope["summary"]),
    }


@app.get("/v1/artifacts/{artifact_id}/metadata")
def artifact_metadata(artifact_id: str) -> dict[str, Any]:
    """Return the actual artifact contract metadata without changing its values."""
    for run in _runs.values():
        artifact = run["artifact"]
        if artifact["id"] == artifact_id:
            _touch_run(run)
            return artifact
        exports = run.get("export_artifacts", {})
        if artifact_id in exports:
            _touch_run(run)
            path = exports[artifact_id]
            with rasterio.open(path) as dataset:
                return {"id": artifact_id, "runId": run["artifact"]["runId"],
                        "filename": path.name, "downloadPath": f"v1/artifacts/{artifact_id}/download",
                        "width": dataset.width, "height": dataset.height, "bands": dataset.count,
                        "crs": dataset.crs.to_string() if dataset.crs else None,
                        "bandOrder": list(DSEN2_CR_BAND_ORDER)}
    raise ApiFailure("ARTIFACT_NOT_FOUND", "Artifact was not found.", 404)


