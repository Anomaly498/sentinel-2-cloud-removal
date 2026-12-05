"""Tests for patch blending, explicit output scaling, and GeoTIFF writing."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from src.inference.dsen2_cr_adapter import ReconstructedSample, run_dsen2_cr_inference
from src.inference.output_reconstruction import (
    UncoveredPixelsError,
    convert_dsen2_cr_output,
    reconstruct_patches,
    write_reconstructed_geotiff,
)
from src.models.model_interface import ReconstructionModel
from src.preprocessing.dsen2_cr_input import DSEN2_CR_BAND_ORDER
from src.preprocessing.pipeline import PreprocessingConfig, preprocess_sample


class IdentityModel(ReconstructionModel):
    """Controlled no-op reconstruction model for end-to-end plumbing tests."""

    def __init__(self):
        super().__init__(in_channels=13, out_channels=13)

    def _reconstruct(self, image, cloud_mask):
        return image


def _write_raster(path: Path, array: np.ndarray, *, transform, nodata=None):
    """Write one small synthetic GeoTIFF with an explicit common grid."""
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=array.shape[1],
        height=array.shape[0],
        count=1,
        dtype=array.dtype,
        crs="EPSG:32643",
        transform=transform,
        nodata=nodata,
    ) as dataset:
        dataset.write(array, 1)
    return path


def _make_preprocessed_sample(tmp_path, *, patch_size=4, stride=3):
    """Create aligned synthetic Sentinel-2-profile rasters and patches."""
    transform = from_origin(500_000, 4_100_000, 10, 10)
    height, width = 5, 7
    reference = _write_raster(
        tmp_path / "reference.tif",
        np.zeros((height, width), dtype=np.float32),
        transform=transform,
    )
    band_paths = []
    for channel, band_name in enumerate(DSEN2_CR_BAND_ORDER):
        values = np.full((height, width), channel * 300 + 100, dtype=np.float32)
        band_paths.append(_write_raster(tmp_path / f"{band_name}.tif", values, transform=transform))
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[1:3, 2:5] = 1
    mask_path = _write_raster(tmp_path / "mask.tif", mask, transform=transform)
    config = PreprocessingConfig(
        band_paths=band_paths,
        reference_raster=reference,
        cloud_mask_path=mask_path,
        data_min=None,
        data_max=None,
        patch_height=patch_size,
        patch_width=patch_size,
        stride=stride,
        cloudy_value=1,
        clear_value=0,
        cloud_mask_nodata_as=None,
        image_resampling="nearest",
        normalization_profile="dsen2_cr",
        band_names=DSEN2_CR_BAND_ORDER,
    )
    return preprocess_sample(config)


@pytest.fixture
def inference_sample(tmp_path):
    """Return a synthetic preprocessed sample and identity-model prediction."""
    sample = _make_preprocessed_sample(tmp_path)
    return run_dsen2_cr_inference(sample, model=IdentityModel(), batch_size=3)


def test_non_overlapping_patch_reconstruction_and_edge_extents(tmp_path):
    """Bottom/right padded edge pixels are cropped and original dimensions restored."""
    sample = run_dsen2_cr_inference(
        _make_preprocessed_sample(tmp_path, patch_size=4, stride=4),
        model=IdentityModel(),
    )
    reconstructed = reconstruct_patches(sample)

    assert reconstructed.image.shape == (13, 5, 7)
    assert reconstructed.coverage.all()
    assert np.all(reconstructed.contribution_counts == 1)
    np.testing.assert_allclose(reconstructed.image, np.stack([
        np.full((5, 7), (channel * 300 + 100) / 2000, dtype=np.float32)
        for channel in range(13)
    ]))


def test_overlapping_patches_are_uniformly_blended(inference_sample):
    """Overlap pixels average the contributions from both adjacent patches."""
    patches = np.stack([
        np.full((13, 4, 4), value, dtype=np.float32)
        for value in (0.0, 2.0, 4.0, 6.0)
    ])
    controlled = replace(inference_sample, reconstructed_patches=patches)
    result = reconstruct_patches(controlled)

    assert result.contribution_counts[0, 0] == 1
    assert result.contribution_counts[0, 3] == 2
    assert result.contribution_counts[3, 3] == 4
    assert result.image[0, 0, 0] == 0.0
    assert result.image[0, 0, 3] == 1.0
    assert result.image[0, 3, 3] == 3.0


def test_edge_patch_valid_extent_excludes_model_padding(inference_sample):
    """The lower-right edge patch contributes only its in-grid 2x4 area."""
    edge = inference_sample.patch_positions[-1]
    assert (edge.row_off, edge.col_off, edge.valid_height, edge.valid_width) == (3, 3, 2, 4)
    result = reconstruct_patches(inference_sample)
    assert result.coverage.shape == (5, 7)
    assert result.coverage.all()


def test_uncovered_pixels_are_reported(inference_sample):
    """A malformed position map raises with a coverage mask and coordinates."""
    positions = list(inference_sample.patch_positions)
    positions[-1] = replace(positions[-1], col_off=0)
    malformed = replace(inference_sample, patch_positions=tuple(positions))

    with pytest.raises(UncoveredPixelsError, match="uncovered") as error:
        reconstruct_patches(malformed)
    assert error.value.uncovered_count > 0
    assert error.value.coverage.shape == (5, 7)
    assert not error.value.coverage[4, 6]


def test_output_conversion_has_explicit_scaling_and_clipping_policy():
    """Scaling is multiplied by 2000; only explicit choices clip or reject."""
    normalized = np.array([[[-1.0, 0.5, 6.0]]], dtype=np.float32)

    unclipped = convert_dsen2_cr_output(normalized)
    np.testing.assert_array_equal(unclipped, [[[-2000.0, 1000.0, 12000.0]]])
    clipped = convert_dsen2_cr_output(normalized, clipping="clip")
    np.testing.assert_array_equal(clipped, [[[0.0, 1000.0, 10000.0]]])
    with pytest.raises(ValueError, match=r"outside \[0, 10000\]"):
        convert_dsen2_cr_output(normalized, clipping="raise")
    with pytest.raises(ValueError, match="clipping"):
        convert_dsen2_cr_output(normalized, clipping="automatic")


def test_geotiff_writer_preserves_grid_and_band_order(tmp_path, inference_sample):
    """Written output uses the stored reference grid and ordered descriptions."""
    reconstructed = reconstruct_patches(inference_sample)
    output_values = convert_dsen2_cr_output(reconstructed.image, clipping="clip")
    output_path = tmp_path / "reconstruction.tif"
    write_reconstructed_geotiff(output_values, reconstructed.metadata, output_path)

    with rasterio.open(output_path) as dataset:
        grid = reconstructed.metadata.target_grid
        assert dataset.count == 13
        assert (dataset.height, dataset.width) == (grid.height, grid.width)
        assert dataset.crs == grid.crs
        assert dataset.transform == grid.transform
        assert dataset.nodata is None
        assert dataset.descriptions == DSEN2_CR_BAND_ORDER
        np.testing.assert_allclose(dataset.read(), output_values)


def test_geotiff_writer_sets_only_explicit_nodata(tmp_path, inference_sample):
    """Nodata is absent by default and written only when the caller selects it."""
    result = reconstruct_patches(inference_sample)
    path = tmp_path / "nodata.tif"
    write_reconstructed_geotiff(result.image, result.metadata, path, nodata=-9999.0)
    with rasterio.open(path) as dataset:
        assert dataset.nodata == -9999.0


def test_end_to_end_preprocess_infer_reconstruct_and_write(tmp_path):
    """Synthetic rasters pass through preprocessing, adapter, blending, and GeoTIFF output."""
    preprocessed = _make_preprocessed_sample(tmp_path)
    predicted = run_dsen2_cr_inference(preprocessed, model=IdentityModel(), batch_size=3)
    reconstructed = reconstruct_patches(predicted)
    source_units = convert_dsen2_cr_output(reconstructed.image, clipping="clip")
    output_path = tmp_path / "end_to_end.tif"
    write_reconstructed_geotiff(source_units, reconstructed.metadata, output_path)

    with rasterio.open(output_path) as output:
        assert output.shape == (5, 7)
        assert output.count == 13
        assert output.crs == preprocessed.metadata.target_grid.crs
        assert output.transform == preprocessed.metadata.target_grid.transform
        for index in range(1, 14):
            expected = np.full((5, 7), (index - 1) * 300 + 100, dtype=np.float32)
            np.testing.assert_allclose(output.read(index), expected)
        assert output.descriptions == DSEN2_CR_BAND_ORDER


def test_geotiff_writer_requires_dimensions_and_explicit_descriptions(tmp_path, inference_sample):
    """Writer refuses mismatched image dimensions and missing band labels."""
    result = reconstruct_patches(inference_sample)
    with pytest.raises(ValueError, match="dimensions"):
        write_reconstructed_geotiff(result.image[:, :, :-1], result.metadata, tmp_path / "bad.tif")
    metadata_without_names = replace(result.metadata, band_names=None)
    with pytest.raises(ValueError, match="band_descriptions"):
        write_reconstructed_geotiff(result.image, metadata_without_names, tmp_path / "unnamed.tif")
