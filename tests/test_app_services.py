"""Synthetic integration tests for the application service layer."""

from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from src.app_services import (
    evaluate_reconstruction,
    export_reconstruction,
    inspect_raster_metadata,
    run_configured_inference,
    validate_band_order,
    validate_preprocessing_inputs,
)
from src.models.model_interface import ReconstructionModel
from src.preprocessing.dsen2_cr_input import DSEN2_CR_BAND_ORDER
from src.preprocessing.pipeline import PreprocessingConfig


class IdentityModel(ReconstructionModel):
    """Tiny controlled model for checking service integration without weights."""

    def __init__(self):
        super().__init__(in_channels=13, out_channels=13)

    def _reconstruct(self, image, cloud_mask):
        return image


def _write_raster(path: Path, values: np.ndarray, *, count: int = 1) -> Path:
    """Write a small georeferenced synthetic raster for service tests."""
    values = np.asarray(values)
    if values.ndim == 2:
        values = np.repeat(values[np.newaxis], count, axis=0)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=values.shape[2],
        height=values.shape[1],
        count=values.shape[0],
        dtype=values.dtype,
        crs="EPSG:32643",
        transform=from_origin(500_000, 4_100_000, 10, 10),
    ) as dataset:
        dataset.write(values)
    return path


@pytest.fixture
def app_sample(tmp_path):
    """Build the separate-band, reference, and binary-mask input contract."""
    values = []
    band_paths = []
    for index, band_name in enumerate(DSEN2_CR_BAND_ORDER):
        band = np.full((8, 8), 100 * (index + 1), dtype=np.uint16)
        values.append(band)
        band_paths.append(_write_raster(tmp_path / f"{band_name}.tif", band))
    reference = _write_raster(tmp_path / "reference.tif", np.zeros((8, 8), dtype=np.uint8))
    mask_values = np.zeros((8, 8), dtype=np.uint8)
    mask_values[:4, :4] = 1
    mask = _write_raster(tmp_path / "mask.tif", mask_values)
    config = PreprocessingConfig(
        band_paths=tuple(band_paths),
        reference_raster=reference,
        cloud_mask_path=mask,
        data_min=None,
        data_max=None,
        patch_height=8,
        patch_width=8,
        stride=8,
        cloudy_value=1,
        clear_value=0,
        cloud_mask_nodata_as=None,
        normalization_profile="dsen2_cr",
        band_names=DSEN2_CR_BAND_ORDER,
    )
    return config, np.stack(values), mask_values


def test_band_order_is_checked_without_reordering():
    """Canonical order passes; a swapped pair is rejected in place."""
    assert validate_band_order(DSEN2_CR_BAND_ORDER) == DSEN2_CR_BAND_ORDER
    swapped = list(DSEN2_CR_BAND_ORDER)
    swapped[0], swapped[1] = swapped[1], swapped[0]
    with pytest.raises(ValueError, match="exact order"):
        validate_band_order(swapped)


def test_metadata_inspection_and_validation_reject_multiband_upload(app_sample, tmp_path):
    """Metadata is read and a multiband input is not accepted as one band."""
    config, _, _ = app_sample
    info = inspect_raster_metadata(config.band_paths[0])
    assert info.band_count == 1
    assert (info.height, info.width) == (8, 8)
    assert info.crs == "EPSG:32643"
    assert info.transform == from_origin(500_000, 4_100_000, 10, 10)
    assert len(validate_preprocessing_inputs(config)) == 15

    multi = _write_raster(tmp_path / "multiband.tif", np.zeros((8, 8), dtype=np.uint8), count=13)
    invalid = PreprocessingConfig(
        **{**config.__dict__, "band_paths": (multi,) + tuple(config.band_paths[1:])}
    )
    with pytest.raises(ValueError, match="single-band raster"):
        validate_preprocessing_inputs(invalid)


def test_inference_service_uses_existing_pipeline_and_controlled_model(app_sample):
    """The service calls core preprocessing and inference with 13 channels."""
    config, raw_bands, _ = app_sample
    sample, result = run_configured_inference(
        config,
        model=IdentityModel(),
        batch_size=3,
        device="cpu",
    )
    assert sample.image_patches.shape == (1, 13, 8, 8)
    assert sample.image_patches.dtype == np.float32
    np.testing.assert_allclose(sample.image_patches[:, :, 0, 0], raw_bands[:, 0, 0][None] / 2000)
    assert result.reconstructed_patches.shape == (1, 13, 8, 8)
    assert result.mask_patches.shape == (1, 1, 8, 8)
    assert result.band_names == DSEN2_CR_BAND_ORDER


def test_export_service_writes_grid_and_descriptions(app_sample, tmp_path):
    """Export delegates stitching, explicit scaling, and GeoTIFF writing."""
    config, _, _ = app_sample
    _, result = run_configured_inference(config, model=IdentityModel())
    destination = tmp_path / "reconstructed.tif"
    exported = export_reconstruction(result, destination, clipping="clip")
    assert exported.path == destination
    np.testing.assert_allclose(exported.image[:, 0, 0], np.arange(1, 14) * 100)
    with rasterio.open(destination) as dataset:
        assert (dataset.count, dataset.height, dataset.width) == (13, 8, 8)
        assert dataset.crs.to_string() == "EPSG:32643"
        assert dataset.transform == from_origin(500_000, 4_100_000, 10, 10)
        assert dataset.descriptions == DSEN2_CR_BAND_ORDER


def test_evaluation_reports_global_and_optional_cloud_metrics():
    """Global metrics work without a mask; binary masks enable region metrics."""
    reference = np.zeros((13, 8, 8), dtype=np.float32)
    reconstruction = reference.copy()
    reconstruction[:, :4, :4] = 2
    without_mask = evaluate_reconstruction(reference, reconstruction, data_range=5)
    assert without_mask["global"]["mae"] == pytest.approx(0.5)
    assert without_mask["cloud_region_metrics_available"] is False
    assert without_mask["cloudy"] is None

    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[:4, :4] = 1
    with_mask = evaluate_reconstruction(reference, reconstruction, data_range=5, cloud_mask=mask)
    assert with_mask["cloud_region_metrics_available"] is True
    assert with_mask["cloudy"]["mae"] == pytest.approx(2.0)
    assert with_mask["clear"]["mae"] == pytest.approx(0.0)
    with pytest.raises(ValueError, match="binary labels"):
        evaluate_reconstruction(reference, reconstruction, data_range=5, cloud_mask=mask * 2)


def test_validation_explains_missing_mask(app_sample):
    """The service refuses to fabricate a missing cloud mask."""
    config, _, _ = app_sample
    config_without_mask = PreprocessingConfig(**{**config.__dict__, "cloud_mask_path": None})
    with pytest.raises(ValueError, match="mask cannot be fabricated"):
        validate_preprocessing_inputs(config_without_mask)
