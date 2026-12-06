"""Synthetic HTTP contract tests for the optional Python frontend facade."""

from __future__ import annotations

import json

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


def _tiff_bytes(value: int) -> bytes:
    """Make a tiny georeferenced single-band TIFF for one optical input."""
    with MemoryFile() as memory:
        with memory.open(
            driver="GTiff", width=8, height=8, count=1, dtype="uint16",
            crs="EPSG:32643", transform=from_origin(500_000, 4_100_000, 10, 10),
        ) as dataset:
            dataset.write(np.full((1, 8, 8), value, dtype=np.uint16))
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
