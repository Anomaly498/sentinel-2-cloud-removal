"""Tests for the DSen2-CR-specific optical input contract."""

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from src.preprocessing.dsen2_cr_input import (
    DSEN2_CR_BAND_ORDER,
    preprocess_dsen2_cr_optical,
)
from src.preprocessing.pipeline import PreprocessingConfig, preprocess_sample


def test_hwc_values_are_clipped_scaled_and_returned_channel_first():
    """The exact checkpoint transform preserves the incoming band order."""
    image = np.zeros((2, 3, 13), dtype=np.float64)
    for channel in range(13):
        image[:, :, channel] = channel * 1000
    image[0, 0, 0] = -500
    image[0, 1, 1] = 15000
    expected = np.moveaxis(np.clip(image, 0, 10000) / 2000, -1, 0).astype(np.float32)

    processed = preprocess_dsen2_cr_optical(
        image,
        channel_axis=-1,
        band_names=DSEN2_CR_BAND_ORDER,
    )

    assert processed.shape == (13, 2, 3)
    assert processed.dtype == np.float32
    assert processed.flags.c_contiguous
    np.testing.assert_array_equal(processed, expected)
    assert processed.min() == 0
    assert processed.max() == 5


def test_chw_input_keeps_its_channel_order():
    """Already channel-first data is returned with no channel reordering."""
    image = np.stack([np.full((2, 2), value, dtype=np.uint16) for value in range(13)])

    processed = preprocess_dsen2_cr_optical(image, channel_axis=0)

    assert processed.shape == image.shape
    np.testing.assert_allclose(processed[:, 0, 0], np.arange(13, dtype=np.float32) / 2000)


@pytest.mark.parametrize("channel_count", [12, 14, 15])
def test_wrong_channel_count_is_rejected(channel_count):
    """The pretrained model contract accepts exactly 13 optical channels."""
    with pytest.raises(ValueError, match="exactly 13"):
        preprocess_dsen2_cr_optical(np.zeros((3, 4, channel_count)), channel_axis=-1)


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((3, 4)),
        np.zeros((1, 3, 4, 13)),
        np.zeros((0, 3, 13)),
        np.zeros((3, 4, 12)),
    ],
)
def test_invalid_dimensions_are_rejected(image):
    """Unsupported ranks, empty dimensions, and missing channels fail early."""
    with pytest.raises(ValueError):
        preprocess_dsen2_cr_optical(image, channel_axis=-1)


@pytest.mark.parametrize(
    "image",
    [
        np.full((2, 3, 13), "1", dtype=object),
        np.ones((2, 3, 13), dtype=np.complex64),
        np.ones((2, 3, 13), dtype=bool),
    ],
)
def test_non_real_numeric_arrays_are_rejected(image):
    """Object, complex, and boolean arrays are not valid reflectance inputs."""
    with pytest.raises(TypeError, match="real numeric"):
        preprocess_dsen2_cr_optical(image)


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_nonfinite_values_are_rejected(bad_value):
    """Invalid reflectance values are not hidden by clipping."""
    image = np.zeros((2, 3, 13), dtype=np.float32)
    image[0, 0, 0] = bad_value
    with pytest.raises(ValueError, match="NaN or infinite"):
        preprocess_dsen2_cr_optical(image)


def test_invalid_axis_or_band_order_is_rejected():
    """Layout and optional band-name declarations are explicit contracts."""
    image = np.zeros((2, 3, 13), dtype=np.uint16)
    with pytest.raises(ValueError, match="channel_axis"):
        preprocess_dsen2_cr_optical(image, channel_axis=1)
    with pytest.raises(ValueError, match="band_names"):
        preprocess_dsen2_cr_optical(image, band_names=tuple(reversed(DSEN2_CR_BAND_ORDER)))
    with pytest.raises(ValueError, match="band_names"):
        preprocess_dsen2_cr_optical(image, band_names=DSEN2_CR_BAND_ORDER[:-1])


def _write_single_band(path, values, transform):
    """Write a small georeferenced floating raster for pipeline integration."""
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=values.shape[1],
        height=values.shape[0],
        count=1,
        dtype=values.dtype,
        crs="EPSG:32643",
        transform=transform,
    ) as dataset:
        dataset.write(values, 1)
    return path


def test_preprocessing_pipeline_dsen2_profile_uses_exact_checkpoint_transform(tmp_path):
    """The opt-in pipeline profile returns synchronized, model-ready patches."""
    transform = from_origin(500_000, 4_100_000, 10, 10)
    reference = _write_single_band(
        tmp_path / "reference.tif", np.zeros((4, 4), dtype=np.float32), transform
    )
    band_paths = []
    for channel, band_name in enumerate(DSEN2_CR_BAND_ORDER):
        values = np.full((4, 4), channel * 1000, dtype=np.float32)
        if channel == 0:
            values[0, 0] = -500
            values[0, 1] = 15000
        band_paths.append(
            _write_single_band(tmp_path / f"{band_name}.tif", values, transform)
        )
    mask_path = _write_single_band(
        tmp_path / "mask.tif", np.zeros((4, 4), dtype=np.float32), transform
    )

    config = PreprocessingConfig(
        band_paths=tuple(band_paths),
        reference_raster=reference,
        cloud_mask_path=mask_path,
        data_min=None,
        data_max=None,
        patch_height=2,
        patch_width=2,
        cloudy_value=1,
        clear_value=0,
        cloud_mask_nodata_as=None,
        normalization_profile="dsen2_cr",
        band_names=DSEN2_CR_BAND_ORDER,
    )
    sample = preprocess_sample(config)

    assert sample.image_patches.shape == (4, 13, 2, 2)
    assert sample.image_patches.dtype == np.float32
    assert sample.mask_patches.shape == (4, 1, 2, 2)
    np.testing.assert_allclose(sample.image_patches[0, :, 0, 0], np.minimum(np.arange(13) / 2, 5))
    assert sample.image_patches[0, 0, 0, 0] == 0
    np.testing.assert_array_equal(sample.metadata.band_names, DSEN2_CR_BAND_ORDER)
    assert sample.metadata.normalization_profile == "dsen2_cr"
    assert sample.metadata.data_min == 0
    assert sample.metadata.data_max == 10000
    assert sample.metadata.output_min == 0
    assert sample.metadata.output_max == 5


def test_preprocessing_pipeline_dsen2_profile_requires_named_order(tmp_path):
    """DSen2 mode refuses unnamed or incorrectly ordered band paths."""
    transform = from_origin(500_000, 4_100_000, 10, 10)
    reference = _write_single_band(
        tmp_path / "reference.tif", np.zeros((1, 1), dtype=np.float32), transform
    )
    paths = tuple(
        _write_single_band(tmp_path / f"band_{index}.tif", np.zeros((1, 1), dtype=np.float32), transform)
        for index in range(13)
    )
    mask = _write_single_band(tmp_path / "mask.tif", np.zeros((1, 1), dtype=np.float32), transform)
    config = PreprocessingConfig(
        band_paths=paths,
        reference_raster=reference,
        cloud_mask_path=mask,
        data_min=None,
        data_max=None,
        patch_height=1,
        cloudy_value=1,
        clear_value=0,
        cloud_mask_nodata_as=None,
        normalization_profile="dsen2_cr",
    )

    with pytest.raises(ValueError, match="band_names in this exact order"):
        preprocess_sample(config)
