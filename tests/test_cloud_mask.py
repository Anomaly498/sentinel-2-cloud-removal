"""Tests for cloud-mask conversion, resizing, reprojection, and patching."""

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from src.data.cloud_mask import (
    align_cloud_mask,
    convert_cloud_mask,
    extract_aligned_image_mask_patches,
    extract_mask_patches,
    load_cloud_mask,
    resize_cloud_mask,
)


def write_mask(path, values, *, transform=None, crs="EPSG:32643", nodata=None):
    """Write a temporary single-band mask raster with geospatial metadata."""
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


def test_binary_conversion_accepts_2d_and_single_channel_3d_masks():
    """Both supported layouts produce the same 2-D uint8 binary mask."""
    mask_2d = np.array([[0, 1], [1, 0]], dtype=np.uint8)

    converted_2d = convert_cloud_mask(mask_2d)
    converted_3d = convert_cloud_mask(mask_2d[np.newaxis, ...])

    assert converted_2d.shape == (2, 2)
    assert converted_2d.dtype == np.uint8
    np.testing.assert_array_equal(converted_2d, mask_2d)
    np.testing.assert_array_equal(converted_3d, mask_2d)


def test_cloudy_and_clear_convention_is_configurable():
    """Explicit source class values map to canonical 0-clear and 1-cloudy."""
    source = np.array([[0, 255], [255, 0]], dtype=np.uint8)

    binary = convert_cloud_mask(source, cloudy_value=255, clear_value=0)

    np.testing.assert_array_equal(binary, [[0, 1], [1, 0]])


@pytest.mark.parametrize("mask", [np.array([[0, 1, 2]]), np.array([[0.0, np.nan]])])
def test_unconfigured_mask_values_are_rejected(mask):
    """Values outside the exact configured classes are never guessed."""
    with pytest.raises(ValueError, match="outside the configured"):
        convert_cloud_mask(mask)


def test_unsupported_mask_shapes_and_types_are_rejected():
    """Only a 2-D mask or a one-channel 3-D mask is accepted."""
    with pytest.raises(ValueError, match=r"shape \[1, height, width\]"):
        convert_cloud_mask(np.zeros((2, 3, 4), dtype=np.uint8))
    with pytest.raises(ValueError, match="dimensions"):
        convert_cloud_mask(np.zeros((1, 2, 3, 4), dtype=np.uint8))
    with pytest.raises(TypeError, match="NumPy array"):
        convert_cloud_mask([[0, 1]])
    with pytest.raises(TypeError, match="numeric or boolean"):
        convert_cloud_mask(np.array([["clear", "cloud"]]))


def test_nearest_neighbor_resize_keeps_mask_binary():
    """Resizing categorical labels uses nearest samples and introduces no classes."""
    mask = np.array([[0, 1], [1, 0]], dtype=np.uint8)

    resized = resize_cloud_mask(mask, target_height=4, target_width=4)

    assert resized.shape == (4, 4)
    assert set(np.unique(resized)) <= {0, 1}
    np.testing.assert_array_equal(
        resized,
        [[0, 0, 1, 1], [0, 0, 1, 1], [1, 1, 0, 0], [1, 1, 0, 0]],
    )


def test_load_cloud_mask_requires_explicit_nodata_mapping(tmp_path):
    """Raster nodata is rejected by default and accepted only with an explicit class."""
    path = write_mask(
        tmp_path / "mask_with_nodata.tif",
        np.array([[0, 255], [1, 0]], dtype=np.uint8),
        transform=from_origin(0, 20, 10, 10),
        nodata=255,
    )

    with pytest.raises(ValueError, match="nodata pixels"):
        load_cloud_mask(path)
    loaded = load_cloud_mask(path, nodata_as=0)
    np.testing.assert_array_equal(loaded, [[0, 0], [1, 0]])


def test_geospatial_alignment_uses_reference_grid_and_nearest_resampling(tmp_path):
    """A mask raster is reprojection-aligned to the reference raster dimensions."""
    source = write_mask(
        tmp_path / "coarse_mask.tif",
        np.array([[0, 1], [1, 0]], dtype=np.uint8),
        transform=from_origin(500_000, 4_100_000, 20, 20),
    )
    reference = write_mask(
        tmp_path / "reference.tif",
        np.zeros((4, 4), dtype=np.uint8),
        transform=from_origin(500_000, 4_100_000, 10, 10),
    )

    aligned, metadata = align_cloud_mask(source, reference=reference)

    with rasterio.open(reference) as reference_dataset:
        assert aligned.shape == (reference_dataset.height, reference_dataset.width)
        assert metadata.crs == reference_dataset.crs
        assert metadata.transform == reference_dataset.transform
        assert metadata.resampling == "nearest"
    np.testing.assert_array_equal(
        aligned,
        [[0, 0, 1, 1], [0, 0, 1, 1], [1, 1, 0, 0], [1, 1, 0, 0]],
    )


def test_geospatial_alignment_requires_explicit_handling_of_uncovered_pixels(tmp_path):
    """Cells outside source coverage need an explicit clear/cloud assignment."""
    source = write_mask(
        tmp_path / "small_mask.tif",
        np.array([[1, 0]], dtype=np.uint8),
        transform=from_origin(0, 10, 5, 5),
    )
    reference = write_mask(
        tmp_path / "larger_reference.tif",
        np.zeros((4, 4), dtype=np.uint8),
        transform=from_origin(-5, 15, 5, 5),
    )

    with pytest.raises(ValueError, match="nodata or uncovered"):
        align_cloud_mask(source, reference=reference)
    aligned, _ = align_cloud_mask(source, reference=reference, nodata_as=0)
    assert set(np.unique(aligned)) <= {0, 1}
    assert aligned[0, 0] == 0


def test_mask_patch_extraction_matches_existing_patch_grid():
    """Mask patches use the shared extractor's order, stride, and edge padding."""
    mask = (np.arange(5 * 7).reshape(5, 7) % 2).astype(np.uint8)

    patches = extract_mask_patches(mask, patch_height=3, patch_width=4, stride=(2, 3))

    assert patches.shape == (4, 1, 3, 4)
    assert set(np.unique(patches)) <= {0, 1}
    np.testing.assert_array_equal(patches[0, 0], mask[:3, :4])
    np.testing.assert_array_equal(patches[1, 0, :, :3], mask[:3, 3:6])


def test_image_and_mask_patch_indices_stay_spatially_aligned():
    """The paired helper extracts corresponding image and mask windows together."""
    rows, columns = np.indices((5, 7))
    spatial_values = rows * 10 + columns
    image = np.stack([spatial_values, spatial_values + 100]).astype(np.float32)
    mask = (spatial_values % 2).astype(np.uint8)

    image_patches, mask_patches = extract_aligned_image_mask_patches(
        image, mask, patch_height=3, patch_width=4, stride=(2, 3)
    )

    assert image_patches.shape == (4, 2, 3, 4)
    assert mask_patches.shape == (4, 1, 3, 4)
    assert image_patches.shape[0] == mask_patches.shape[0]
    np.testing.assert_array_equal(mask_patches[:, 0], image_patches[:, 0] % 2)


def test_invalid_conventions_resize_and_patch_settings_are_rejected():
    """Equal classes and invalid dimensions or patch settings produce clear errors."""
    mask = np.zeros((3, 4), dtype=np.uint8)
    with pytest.raises(ValueError, match="different"):
        convert_cloud_mask(mask, cloudy_value=1, clear_value=1)
    with pytest.raises(ValueError):
        resize_cloud_mask(mask, target_height=0, target_width=4)
    with pytest.raises(ValueError):
        extract_mask_patches(mask, patch_height=2, patch_width=2, stride=3)


def test_paired_patches_require_matching_spatial_dimensions():
    """Image and mask cannot be patched together if their grids differ."""
    image = np.zeros((3, 4, 5), dtype=np.float32)
    mask = np.zeros((4, 4), dtype=np.uint8)

    with pytest.raises(ValueError, match="spatial dimensions must match"):
        extract_aligned_image_mask_patches(image, mask, patch_height=2)
