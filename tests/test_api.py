"""Synthetic HTTP contract tests for the optional Python frontend facade."""

from __future__ import annotations

import json
import time

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("multipart")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient
from rasterio.io import MemoryFile
from rasterio.transform import from_origin

from src.api import main as api
from src.models.model_interface import ReconstructionModel
from src.preprocessing.dsen2_cr_input import DSEN2_CR_BAND_ORDER


class IdentityModel(ReconstructionModel):
    """Controlled model double; it returns the actual model input unchanged."""

    def __init__(self):
        super().__init__(in_channels=13, out_channels=13)

    def _reconstruct(self, image, cloud_mask):
        return image


def _tiff_bytes(value: int, *, width: int = 8, height: int = 8) -> bytes:
    """Make a tiny georeferenced single-band TIFF for one optical input."""
    with MemoryFile() as memory:
        with memory.open(
            driver="GTiff", width=width, height=height, count=1, dtype="uint16",
            crs="EPSG:32643", transform=from_origin(500_000, 4_100_000, 10, 10),
        ) as dataset:
            dataset.write(np.full((1, height, width), value, dtype=np.uint16))
        return memory.read()


def _multiband_tiff_bytes(values: np.ndarray) -> bytes:
    """Encode a small channel-first reference TIFF on the synthetic scene grid."""
    with MemoryFile() as memory:
        with memory.open(
            driver="GTiff", width=8, height=8, count=13, dtype="float32",
            crs="EPSG:32643", transform=from_origin(500_000, 4_100_000, 10, 10),
        ) as dataset:
            dataset.write(values.astype(np.float32))
        return memory.read()


def _mask_tiff_bytes(values: np.ndarray) -> bytes:
    """Encode a one-band categorical mask with the requested label values."""
    with MemoryFile() as memory:
        with memory.open(
            driver="GTiff", width=8, height=8, count=1, dtype="uint8",
            crs="EPSG:32643", transform=from_origin(500_000, 4_100_000, 10, 10),
        ) as dataset:
            dataset.write(values.astype(np.uint8), 1)
        return memory.read()


def _wait_result(client: TestClient, response):
    """Fetch a submitted job after its TestClient background task completes."""
    assert response.status_code == 202
    pending = response.json()
    return client.get(f"/v1/jobs/{pending['jobId']}").json()


def test_health_reports_local_no_sar_contract(monkeypatch, tmp_path):
    """Health identifies the supported checkpoint contract without a fake run."""
    monkeypatch.setattr(api, "CHECKPOINT_PATH", tmp_path / "missing.hdf5")
    response = TestClient(api.app).get("/health")
    assert response.status_code == 200
    assert response.json()["checkpointAvailable"] is False
    assert response.json()["bandOrder"] == list(DSEN2_CR_BAND_ORDER)
    assert response.json()["inputChannels"] == 13


def test_upload_to_reconstruction_returns_real_geotiff(monkeypatch, tmp_path):
    """Exercise upload, server checks, existing preprocessing, inference and export."""
    monkeypatch.setattr(api, "DATA_ROOT", tmp_path / "api-data")
    monkeypatch.setattr(api, "PATCH_SIZE", 8)
    monkeypatch.setattr(api, "_active_model", lambda: IdentityModel())
    client = TestClient(api.app)
    client_id = "browser-scene-test"
    manifest = {
        "checkpoint": api.CHECKPOINT,
        "clientSceneId": client_id,
        "bandOrder": list(DSEN2_CR_BAND_ORDER),
    }
    files = {
        f"band_{band}": (f"{band}.tif", _tiff_bytes(i + 1), "image/tiff")
        for i, band in enumerate(DSEN2_CR_BAND_ORDER)
    }
    uploaded = client.post("/v1/scenes", data={"manifest": json.dumps(manifest)}, files=files)
    assert uploaded.status_code == 200, uploaded.text
    receipt = uploaded.json()
    assert receipt["bandOrder"] == list(DSEN2_CR_BAND_ORDER)
    scene_id = receipt["sceneId"]
    payload = {"checkpoint": api.CHECKPOINT, "clientSceneId": client_id}

    validated = _wait_result(client, client.post(f"/v1/scenes/{scene_id}/validation", json=payload))
    assert validated["status"] == "succeeded"
    assert validated["result"] == {"valid": True}
    preprocessed = _wait_result(client, client.post(f"/v1/scenes/{scene_id}/preprocessing", json=payload))
    assert preprocessed["status"] == "succeeded"
    preprocessing_id = preprocessed["result"]["preprocessingId"]
    sample = api._preprocessed[preprocessing_id]
    assert sample.image_patches.shape == (1, 13, 8, 8)
    assert sample.mask_patches is None

    inference_payload = {
        **payload, "sceneId": scene_id, "preprocessingId": preprocessing_id,
    }
    inferred = _wait_result(client, client.post("/v1/reconstructions", json=inference_payload))
    assert inferred["status"] == "succeeded", inferred
    run_id = inferred["result"]["runId"]
    artifact = inferred["result"]["artifact"]
    assert artifact["bands"] == 13
    assert artifact["bandOrder"] == list(DSEN2_CR_BAND_ORDER)
    downloaded = client.get("/" + artifact["downloadPath"])
    assert downloaded.status_code == 200
    assert downloaded.content[:4] in (b"II*\x00", b"MM\x00*")
    with MemoryFile(downloaded.content) as memory:
        with memory.open() as raster:
            assert (raster.count, raster.height, raster.width) == (13, 8, 8)
            assert raster.crs.to_string() == "EPSG:32643"
            assert raster.transform == from_origin(500_000, 4_100_000, 10, 10)
    unavailable = client.post(f"/v1/reconstructions/{run_id}/evaluation", files={})
    assert unavailable.status_code == 200
    assert unavailable.json()["available"] is False
    assert unavailable.json()["cloudRegionMetricsAvailable"] is False

    reference = np.broadcast_to(np.arange(1, 14, dtype=np.float32)[:, None, None], (13, 8, 8)) + 10
    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[:, :4] = 255
    evaluation_data = {
        "client_scene_id": client_id,
        "band_order": json.dumps(list(DSEN2_CR_BAND_ORDER)),
        "reference_units": "synthetic units",
        "reference_relationship": "synthetic paired test reference",
        "data_range": "100",
        "cloudy_scale": "1", "cloudy_offset": "0",
        "reference_scale": "1", "reference_offset": "0",
        "output_scale": "1", "output_offset": "0",
        "cloud_value": "255", "mask_provenance": "synthetic test mask with explicit 0/255 labels",
        "reference_id": "ref-test", "mask_id": "mask-test", "evaluation_key": "test-evaluation-key",
    }
    evaluated = client.post(
        f"/v1/reconstructions/{run_id}/evaluation",
        data=evaluation_data,
        files={
            "reference": ("reference.tif", _multiband_tiff_bytes(reference), "image/tiff"),
            "mask": ("mask.tif", _mask_tiff_bytes(mask), "image/tiff"),
        },
    )
    assert evaluated.status_code == 200, evaluated.text
    report = evaluated.json()["report"]
    assert report["key"] == "test-evaluation-key"
    assert report["bandOrder"] == list(DSEN2_CR_BAND_ORDER)
    assert report["provenance"]["referenceId"] == "ref-test"
    assert report["maskValidation"]["cloudPixels"] == 32
    assert report["cloudRegion"]["status"] == "available"
    assert len(report["wholeImage"]["perBand"]) == 13
    assert report["wholeImage"]["perBand"][0]["band"] == "B01"
    assert report["wholeImage"]["perBand"][0]["validBandPixels"] == 64
    assert report["cloudRegion"]["perBand"][0]["validBandPixels"] == 32
    assert report["wholeImage"]["summary"]["validBandPixels"] == 13 * 64


def test_upload_rejects_declared_band_order_mismatch():
    """Wrong channel declarations fail before any image is processed."""
    order = list(DSEN2_CR_BAND_ORDER)
    order[0], order[1] = order[1], order[0]
    manifest = {"checkpoint": api.CHECKPOINT, "clientSceneId": "x", "bandOrder": order}
    response = TestClient(api.app).post("/v1/scenes", data={"manifest": json.dumps(manifest)})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "INVALID_BAND_ORDER"


def test_demo_token_protects_every_v1_route_but_health_remains_public(monkeypatch):
    monkeypatch.setattr(api, "DEMO_TOKEN", "test-demo-token")
    client = TestClient(api.app)
    assert client.get("/health").status_code == 200
    status = client.get("/v1/status")
    assert status.status_code == 200
    assert status.json()["demoTokenRequired"] is True
    assert "test-demo-token" not in status.text
    protected = [
        ("POST", "/v1/scenes"),
        ("POST", "/v1/scenes/scene/validation"),
        ("POST", "/v1/scenes/scene/preprocessing"),
        ("POST", "/v1/reconstructions"),
        ("GET", "/v1/jobs/job"),
        ("GET", "/v1/artifacts/artifact/download"),
        ("GET", "/v1/artifacts/artifact/metadata"),
        ("POST", "/v1/reconstructions/run/exports"),
        ("POST", "/v1/reconstructions/run/evaluation"),
    ]
    for method, path in protected:
        response = client.request(method, path)
        assert response.status_code == 401, (method, path, response.text)
        assert response.json()["error"]["code"] == "AUTH_REQUIRED"
    wrong = client.post("/v1/scenes", headers={"Authorization": "Bearer wrong"})
    assert wrong.status_code == 401
    cors_wrong = client.post("/v1/scenes", headers={
        "Authorization": "Bearer wrong", "Origin": "http://localhost:3000",
    })
    assert cors_wrong.status_code == 401
    assert cors_wrong.headers["access-control-allow-origin"] == "http://localhost:3000"
    accepted = client.post("/v1/scenes", headers={"Authorization": "Bearer test-demo-token"})
    assert accepted.status_code == 422  # Auth passed; the request then failed manifest validation.


def test_demo_auth_uses_constant_time_comparator(monkeypatch):
    monkeypatch.setattr(api, "DEMO_TOKEN", "expected")
    calls = []
    compare = api.hmac.compare_digest
    monkeypatch.setattr(api.hmac, "compare_digest", lambda left, right: (calls.append((left, right)), compare(left, right))[1])
    response = TestClient(api.app).get("/v1/jobs/missing", headers={"Authorization": "Bearer expected"})
    assert response.status_code == 404
    assert calls == [(b"Bearer expected", b"Bearer expected")]


def test_demo_token_disabled_preserves_local_unauthenticated_api(monkeypatch):
    monkeypatch.setattr(api, "DEMO_TOKEN", "")
    response = TestClient(api.app).get("/v1/jobs/not-found")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "JOB_NOT_FOUND"


@pytest.mark.parametrize("width,height", [(513, 1), (1, 513)])
def test_upload_rejects_width_or_height_above_demo_cap(monkeypatch, tmp_path, width, height):
    monkeypatch.setattr(api, "DATA_ROOT", tmp_path / "api-data")
    monkeypatch.setattr(api, "MAX_WIDTH", 512)
    monkeypatch.setattr(api, "MAX_HEIGHT", 512)
    monkeypatch.setattr(api, "MAX_PIXELS", 262144)
    order = list(DSEN2_CR_BAND_ORDER)
    manifest = {"checkpoint": api.CHECKPOINT, "clientSceneId": f"too-large-{width}-{height}", "bandOrder": order}
    files = {
        f"band_{band}": (f"{band}.tif", _tiff_bytes(i + 1, width=width, height=height), "image/tiff")
        for i, band in enumerate(order)
    }
    client = TestClient(api.app)
    upload = client.post("/v1/scenes", data={"manifest": json.dumps(manifest)}, files=files)
    assert upload.status_code == 413
    assert upload.json()["error"]["code"] == "RASTER_TOO_LARGE"
    assert not list((api.DATA_ROOT / "scenes").iterdir())


@pytest.mark.parametrize("file_limit,total_limit", [(100, 10000), (10000, 1000)])
def test_upload_enforces_per_file_and_total_size_limits(monkeypatch, tmp_path, file_limit, total_limit):
    monkeypatch.setattr(api, "DATA_ROOT", tmp_path / "api-data")
    monkeypatch.setattr(api, "MAX_FILE_BYTES", file_limit)
    monkeypatch.setattr(api, "MAX_TOTAL_BYTES", total_limit)
    order = list(DSEN2_CR_BAND_ORDER)
    manifest = {"checkpoint": api.CHECKPOINT, "clientSceneId": "size-limited", "bandOrder": order}
    files = {
        f"band_{band}": (f"{band}.tif", _tiff_bytes(i + 1), "image/tiff")
        for i, band in enumerate(order)
    }
    response = TestClient(api.app).post("/v1/scenes", data={"manifest": json.dumps(manifest)}, files=files)
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "UPLOAD_TOO_LARGE"
    assert not (api.DATA_ROOT / "scenes").exists() or not list((api.DATA_ROOT / "scenes").iterdir())


def test_second_reconstruction_is_rejected_while_single_slot_is_occupied(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "DATA_ROOT", tmp_path / "api-data")
    scene_id, client_id, preprocessing_id = "busy-scene", "busy-client", "busy-preprocessed"
    scene_dir = api.DATA_ROOT / "scenes" / scene_id
    scene_dir.mkdir(parents=True)
    api._scenes[scene_id] = {
        "clientSceneId": client_id, "checkpoint": api.CHECKPOINT,
        "bandOrder": DSEN2_CR_BAND_ORDER, "paths": (), "directory": scene_dir,
        "preprocessingId": preprocessing_id, "createdAt": time.time(), "lastActivity": time.time(),
    }
    api._preprocessed[preprocessing_id] = object()
    assert api._reconstruction_lock.acquire(blocking=False)
    try:
        response = TestClient(api.app).post("/v1/reconstructions", json={
            "checkpoint": api.CHECKPOINT, "clientSceneId": client_id,
            "sceneId": scene_id, "preprocessingId": preprocessing_id,
        })
    finally:
        api._reconstruction_lock.release()
        api._scenes.pop(scene_id, None)
        api._preprocessed.pop(preprocessing_id, None)
    assert response.status_code == 429
    assert response.json()["error"]["code"] == "RECONSTRUCTION_BUSY"
    assert "retry" in response.json()["error"]["message"].lower()


def test_reconstruction_slot_is_released_after_processing_failure(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "DATA_ROOT", tmp_path / "api-data")
    monkeypatch.setattr(api, "_active_model", lambda: IdentityModel())
    monkeypatch.setattr(api, "run_preprocessed_inference", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("controlled failure")))
    scene_id, client_id, preprocessing_id = "failed-slot-scene", "failed-slot-client", "failed-slot-preprocessed"
    scene_dir = api.DATA_ROOT / "scenes" / scene_id
    scene_dir.mkdir(parents=True)
    api._scenes[scene_id] = {
        "clientSceneId": client_id, "checkpoint": api.CHECKPOINT,
        "bandOrder": DSEN2_CR_BAND_ORDER, "paths": (), "directory": scene_dir,
        "preprocessingId": preprocessing_id, "createdAt": time.time(), "lastActivity": time.time(),
    }
    api._preprocessed[preprocessing_id] = object()
    response = TestClient(api.app).post("/v1/reconstructions", json={
        "checkpoint": api.CHECKPOINT, "clientSceneId": client_id,
        "sceneId": scene_id, "preprocessingId": preprocessing_id,
    })
    try:
        assert response.status_code == 202
        job_id = response.json()["jobId"]
        state = TestClient(api.app).get(f"/v1/jobs/{job_id}").json()
        assert state["status"] == "failed"
        assert not api._reconstruction_lock.locked()
    finally:
        api._scenes.pop(scene_id, None)
        api._preprocessed.pop(preprocessing_id, None)


def test_ttl_cleanup_removes_expired_scene_run_and_registries_but_preserves_active_jobs(monkeypatch, tmp_path):
    root = tmp_path / "api-data"
    monkeypatch.setattr(api, "DATA_ROOT", root)
    monkeypatch.setattr(api, "DATA_TTL_SECONDS", 10)
    scene_id, run_id, pre_id, job_id = "expired-scene", "expired-run", "expired-pre", "expired-job"
    scene_dir = root / "scenes" / scene_id
    run_dir = root / "runs" / run_id
    scene_dir.mkdir(parents=True)
    run_dir.mkdir(parents=True)
    source = scene_dir / "band.tif"
    output = run_dir / "reconstruction.tif"
    source.write_bytes(b"scene")
    output.write_bytes(b"result")
    api._scenes[scene_id] = {
        "clientSceneId": "expired-client", "directory": scene_dir,
        "preprocessingId": pre_id, "createdAt": 0, "lastActivity": 0,
    }
    api._preprocessed[pre_id] = object()
    api._runs[run_id] = {"sceneId": scene_id, "path": output, "createdAt": 0, "lastActivity": 0}
    api._jobs[job_id] = {"sceneId": scene_id, "status": "succeeded"}
    api._job_created_at[job_id] = 0
    api._idempotency["expired-key"] = {"sceneId": scene_id}
    api._idempotency_created_at["expired-key"] = 0

    api.cleanup_expired_data(now=100, force=True)
    assert not scene_dir.exists() and not run_dir.exists()
    assert scene_id not in api._scenes and pre_id not in api._preprocessed
    assert run_id not in api._runs and job_id not in api._jobs
    assert "expired-key" not in api._idempotency

    active_id = "active-scene"
    active_dir = root / "scenes" / active_id
    active_dir.mkdir(parents=True)
    api._scenes[active_id] = {
        "clientSceneId": "active-client", "directory": active_dir,
        "createdAt": 0, "lastActivity": 0,
    }
    active_job = "running-job"
    api._jobs[active_job] = {"sceneId": active_id, "status": "running"}
    api._job_created_at[active_job] = 0
    api.cleanup_expired_data(now=100, force=True)
    assert active_dir.is_dir() and active_id in api._scenes
    api._scenes.pop(active_id, None)
    api._jobs.pop(active_job, None)
    api._job_created_at.pop(active_job, None)


def test_cleanup_never_removes_expired_paths_outside_data_root(monkeypatch, tmp_path):
    root, outside = tmp_path / "api-data", tmp_path / "outside-scene"
    root.mkdir()
    outside.mkdir()
    marker = outside / "keep.txt"
    marker.write_text("keep", encoding="utf-8")
    monkeypatch.setattr(api, "DATA_ROOT", root)
    monkeypatch.setattr(api, "DATA_TTL_SECONDS", 1)
    scene_id = "outside-scene"
    api._scenes[scene_id] = {
        "clientSceneId": "client", "directory": outside,
        "createdAt": 0, "lastActivity": 0,
    }
    api.cleanup_expired_data(now=100, force=True)
    assert marker.read_text(encoding="utf-8") == "keep"
    assert scene_id not in api._scenes


def test_cors_preflight_allows_bearer_header_without_credentials():
    response = TestClient(api.app).options(
        "/v1/scenes",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "authorization,content-type",
        },
    )
    assert response.status_code == 200
    assert "authorization" in response.headers["access-control-allow-headers"].lower()
    assert response.headers["access-control-allow-origin"] == "http://localhost:3000"
    assert "access-control-allow-credentials" not in response.headers
