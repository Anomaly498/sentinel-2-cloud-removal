"""Synthetic integration tests for the single-sample preprocessing pipeline."""

from dataclasses import replace

import numpy as np
import pytest
import rasterio
from rasterio.transform import Affine, from_origin

import src.preprocessing.pipeline as pipeline_module
from src.preprocessing.pipeline import PreprocessingConfig, preprocess_sample


def write_raster(path, values, *, transform, crs="EPSG:32643", nodata=None):
    """Write a temporary single-band GeoTIFF for integration tests."""
    values = np.asarray(values)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=values.shape[1],
        height=values.shape[0],
        count=1,
        dtype=values.dtype,
        crs=crs,
        transform=transform,
        nodata=nodata,
    ) as dataset:
        dataset.write(values, 1)
    return path


@pytest.fixture
def synthetic_sample(tmp_path):
    """Create two ordered image bands, a mask, and a 4x4 target grid."""
    target_transform = from_origin(500_000, 4_100_000, 10, 10)
    reference = write_raster(
        tmp_path / "reference.tif",
        np.zeros((4, 4), dtype=np.uint8),
        transform=target_transform,
    )
    coarse_values = np.array([[0, 1], [2, 3]], dtype=np.uint16)
    fine_values = (np.arange(16, dtype=np.uint16).reshape(4, 4) + 10)
    first_band = write_raster(
        tmp_path / "band_first.tif",
        coarse_values,
        transform=from_origin(500_000, 4_100_000, 20, 20),
    )
    second_band = write_raster(
        tmp_path / "band_second.tif",
        fine_values,
        transform=target_transform,
    )
    mask_values = np.array(
        [[0, 0, 1, 1], [0, 0, 1, 1], [1, 1, 0, 0], [1, 1, 0, 0]],
        dtype=np.uint8,
    )
    cloud_mask = write_raster(
        tmp_path / "cloud_mask.tif",
        mask_values,
        transform=target_transform,
    )
    return {
        "reference": reference,
        "bands": (first_band, second_band),
        "coarse_values": coarse_values,
        "fine_values": fine_values,
        "mask": mask_values,
        "cloud_mask": cloud_mask,
        "target_transform": target_transform,
    }


def make_config(sample, **overrides):
    """Build the default sample config, allowing individual test changes."""
    values = {
        "band_paths": sample["bands"],
        "reference_raster": sample["reference"],
        "cloud_mask_path": sample["cloud_mask"],
        "data_min": [0, 10],
        "data_max": [3, 25],
        "patch_height": 2,
        "patch_width": 2,
        "stride": 2,
        "cloudy_value": 1,
        "clear_value": 0,
        "cloud_mask_nodata_as": None,
        "image_resampling": "nearest",
    }
    values.update(overrides)
    return PreprocessingConfig(**values)


def test_successful_sample_returns_expected_shapes_pixels_and_metadata(synthetic_sample):
    """One sample aligns, normalizes, and creates synchronized 2x2 patches."""
    result = preprocess_sample(make_config(synthetic_sample))

    assert result.image_patches.shape == (4, 2, 2, 2)
    assert result.image_patches.dtype == np.float32
    assert result.mask_patches.shape == (4, 1, 2, 2)
    assert result.mask_patches.dtype == np.uint8
    np.testing.assert_array_equal(result.image_patches[0, 0], np.zeros((2, 2)))
    np.testing.assert_allclose(result.image_patches[1, 0], np.full((2, 2), 1 / 3))
    np.testing.assert_allclose(result.image_patches[2, 0], np.full((2, 2), 2 / 3))
    np.testing.assert_array_equal(result.image_patches[3, 0], np.ones((2, 2)))
    normalized_fine = (synthetic_sample["fine_values"] - 10) / 15
    expected_fine_patches = np.stack(
        [
            normalized_fine[:2, :2],
            normalized_fine[:2, 2:4],
            normalized_fine[2:4, :2],
            normalized_fine[2:4, 2:4],
        ]
    )
    np.testing.assert_allclose(result.image_patches[:, 1], expected_fine_patches)
    expected_mask_patches = np.stack(
        [
            synthetic_sample["mask"][:2, :2],
            synthetic_sample["mask"][:2, 2:4],
            synthetic_sample["mask"][2:4, :2],
            synthetic_sample["mask"][2:4, 2:4],
        ]
    )
    np.testing.assert_array_equal(result.mask_patches[:, 0], expected_mask_patches)
    assert result.metadata.target_grid.transform == synthetic_sample["target_transform"]
    assert result.metadata.target_grid.width == result.metadata.target_grid.height == 4
    assert result.metadata.patch_count == 4
    assert result.metadata.band_paths == tuple(str(path) for path in synthetic_sample["bands"])
    assert result.metadata.image_nodata_policy.startswith("reject non-finite")


def test_configured_band_order_is_preserved(synthetic_sample):
    """Reordering paths and matching bounds reorders output image channels only."""
    config = make_config(
        synthetic_sample,
        band_paths=tuple(reversed(synthetic_sample["bands"])),
        data_min=[10, 0],
        data_max=[25, 3],
    )

    result = preprocess_sample(config)

    normalized_fine = (synthetic_sample["fine_values"] - 10) / 15
    expected_fine_patches = np.stack(
        [
            normalized_fine[:2, :2],
            normalized_fine[:2, 2:4],
            normalized_fine[2:4, :2],
            normalized_fine[2:4, 2:4],
        ]
    )
    np.testing.assert_allclose(result.image_patches[:, 0], expected_fine_patches)
    np.testing.assert_allclose(
        result.image_patches[:, 1],
        np.array([np.full((2, 2), v / 3) for v in (0, 1, 2, 3)]),
    )
    assert result.metadata.band_paths == tuple(str(path) for path in reversed(synthetic_sample["bands"]))


def test_mismatched_target_grid_metadata_is_rejected(synthetic_sample, monkeypatch):
    """Image and mask grid metadata are compared before normalization/patching."""
    original_align_mask = pipeline_module.align_cloud_mask

    def mismatched_mask_grid(*args, **kwargs):
        mask, metadata = original_align_mask(*args, **kwargs)
        return mask, replace(metadata, transform=metadata.transform @ Affine.translation(1, 0))

    monkeypatch.setattr(pipeline_module, "align_cloud_mask", mismatched_mask_grid)

    with pytest.raises(ValueError, match="target-grid metadata do not match"):
        preprocess_sample(make_config(synthetic_sample))


def test_invalid_normalization_configuration_is_rejected(synthetic_sample):
    """Per-band normalization bounds must match the configured band count."""
    config = make_config(synthetic_sample, data_min=[0], data_max=[3, 25])

    with pytest.raises(ValueError, match="exactly 2 per-band values"):
        preprocess_sample(config)


def test_missing_band_or_mask_file_has_a_clear_error(synthetic_sample):
    """Configured input paths are checked before raster processing begins."""
    missing_band = synthetic_sample["reference"].parent / "missing_band.tif"
    with pytest.raises(FileNotFoundError, match=r"band_paths\[0\]"):
        preprocess_sample(make_config(synthetic_sample, band_paths=(missing_band,)))

    missing_mask = synthetic_sample["reference"].parent / "missing_mask.tif"
    with pytest.raises(FileNotFoundError, match="cloud_mask_path"):
        preprocess_sample(make_config(synthetic_sample, cloud_mask_path=missing_mask))


def test_invalid_cloud_mask_configuration_is_rejected(synthetic_sample):
    """The cloudy and clear labels must be explicitly distinct."""
    with pytest.raises(ValueError, match="must be different"):
        preprocess_sample(make_config(synthetic_sample, cloudy_value=0, clear_value=0))


def test_mask_nodata_requires_explicit_policy_and_can_be_classified(synthetic_sample, tmp_path):
    """Mask nodata is rejected by default and mapped only with explicit policy."""
    mask_values = synthetic_sample["mask"].copy()
    mask_values[0, 0] = 255
    nodata_mask = write_raster(
        tmp_path / "mask_with_nodata.tif",
        mask_values,
        transform=synthetic_sample["target_transform"],
        nodata=255,
    )

    strict = make_config(synthetic_sample, cloud_mask_path=nodata_mask)
    with pytest.raises(ValueError, match="nodata or uncovered"):
        preprocess_sample(strict)

    treat_as_clear = make_config(
        synthetic_sample,
        cloud_mask_path=nodata_mask,
        cloud_mask_nodata_as=0,
    )
    result = preprocess_sample(treat_as_clear)
    assert result.mask_patches[0, 0, 0, 0] == 0
    assert result.metadata.cloud_mask_nodata_as == 0


def test_nonfinite_aligned_image_values_are_rejected(synthetic_sample, tmp_path):
    """Image nodata is not silently normalized or replaced with a fill value."""
    nodata_band = write_raster(
        tmp_path / "band_with_nodata.tif",
        np.array([[0, 1], [2, 999]], dtype=np.uint16),
        transform=from_origin(500_000, 4_100_000, 20, 20),
        nodata=999,
    )
    config = make_config(synthetic_sample, band_paths=(nodata_band, synthetic_sample["bands"][1]), data_min=[0, 10], data_max=[3, 25])

    with pytest.raises(ValueError, match="non-finite value"):
        preprocess_sample(config)
