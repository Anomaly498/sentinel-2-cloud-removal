"""Synthetic GeoTIFF tests for CRS-aware raster reprojection."""

import numpy as np
import pytest
import rasterio
from rasterio.transform import Affine, from_origin

from src.data.geospatial_aligner import GeospatialAlignmentError, align_rasters_to_grid


def write_single_band(path, values, *, crs="EPSG:32643", transform=None, nodata=None):
    """Write a small single-band GeoTIFF with configurable geospatial metadata."""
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


def test_aligns_different_source_resolutions_to_reference_grid(tmp_path):
    """A coarse and fine source both produce the reference raster's grid."""
    coarse = write_single_band(
        tmp_path / "coarse.tif",
        np.array([[1, 2], [3, 4]], dtype=np.uint16),
        transform=from_origin(500_000, 4_100_000, 20, 20),
    )
    fine = write_single_band(
        tmp_path / "fine.tif",
        np.full((4, 4), 9, dtype=np.uint16),
        transform=from_origin(500_000, 4_100_000, 10, 10),
    )
    reference = write_single_band(
        tmp_path / "reference.tif",
        np.zeros((4, 4), dtype=np.uint8),
        transform=from_origin(500_000, 4_100_000, 10, 10),
    )

    image, metadata = align_rasters_to_grid(
        [coarse, fine], reference=reference, resampling="nearest", dst_nodata=-9999
    )

    with rasterio.open(reference) as reference_dataset:
        assert image.shape == (2, reference_dataset.height, reference_dataset.width)
        assert metadata.crs == reference_dataset.crs
        assert metadata.transform == reference_dataset.transform
        assert metadata.width == reference_dataset.width == 4
        assert metadata.height == reference_dataset.height == 4
    np.testing.assert_array_equal(image[0], np.repeat(np.repeat([[1, 2], [3, 4]], 2, axis=0), 2, axis=1))
    np.testing.assert_array_equal(image[1], np.full((4, 4), 9))
    assert metadata.resolution == (10.0, 10.0)


def test_explicit_target_crs_reprojects_sources_and_preserves_band_order(tmp_path):
    """Explicit grid configuration can change CRS and retains input sequence order."""
    first = write_single_band(
        tmp_path / "band_a.tif",
        np.full((2, 2), 4, dtype=np.uint8),
        crs="EPSG:3857",
        transform=from_origin(-1000, 1000, 1000, 1000),
    )
    second = write_single_band(
        tmp_path / "band_b.tif",
        np.full((2, 2), 12, dtype=np.uint8),
        crs="EPSG:3857",
        transform=from_origin(-1000, 1000, 1000, 1000),
    )
    target_transform = from_origin(-0.009, 0.009, 0.0045, 0.0045)

    image, metadata = align_rasters_to_grid(
        [second, first],
        target_crs="EPSG:4326",
        target_transform=target_transform,
        target_width=4,
        target_height=4,
        resampling="nearest",
        dst_nodata=-1,
    )

    assert image.shape == (2, 4, 4)
    assert metadata.crs.to_epsg() == 4326
    assert metadata.transform == target_transform
    assert metadata.source_paths == (str(second), str(first))
    assert np.any(image[0] == 12)
    assert np.any(image[1] == 4)


def test_bilinear_resampling_is_supported(tmp_path):
    """Continuous source values can be reprojected with bilinear interpolation."""
    source = write_single_band(
        tmp_path / "gradient.tif",
        np.array([[0, 10], [20, 30]], dtype=np.float32),
        transform=from_origin(0, 20, 10, 10),
    )
    reference = write_single_band(
        tmp_path / "reference.tif",
        np.zeros((4, 4), dtype=np.uint8),
        transform=from_origin(0, 20, 5, 5),
    )

    image, metadata = align_rasters_to_grid([source], reference=reference, resampling="bilinear")

    assert image.shape == (1, 4, 4)
    assert image.dtype.kind == "f"
    assert metadata.resampling == "bilinear"
    assert np.isfinite(image).all()
    assert image.min() >= 0 and image.max() <= 30


def test_source_without_crs_is_rejected(tmp_path):
    """An ungeoreferenced input is not aligned by guessing a CRS."""
    source = write_single_band(
        tmp_path / "no_crs.tif", np.ones((2, 2), dtype=np.uint8), crs=None,
        transform=from_origin(0, 20, 10, 10),
    )
    target = from_origin(0, 20, 10, 10)

    with pytest.raises(ValueError, match="no CRS"):
        align_rasters_to_grid(
            [source], target_crs="EPSG:32643", target_transform=target, target_width=2, target_height=2
        )


def test_invalid_transform_and_incomplete_target_configuration_are_rejected(tmp_path):
    """Identity transforms and partial target-grid settings fail clearly."""
    identity_source = write_single_band(
        tmp_path / "identity.tif", np.ones((2, 2), dtype=np.uint8), transform=Affine.identity()
    )
    with pytest.raises(ValueError, match="identity transform"):
        align_rasters_to_grid(
            [identity_source], target_crs="EPSG:32643", target_transform=from_origin(0, 2, 1, 1),
            target_width=2, target_height=2,
        )

    valid_source = write_single_band(
        tmp_path / "valid.tif", np.ones((2, 2), dtype=np.uint8), transform=from_origin(0, 2, 1, 1)
    )
    with pytest.raises(ValueError, match="all required"):
        align_rasters_to_grid([valid_source], target_crs="EPSG:32643")


def test_multiband_input_is_rejected_and_missing_input_is_reported(tmp_path):
    """The API requires single-band files and reports absent input paths."""
    multiband_path = tmp_path / "multi.tif"
    with rasterio.open(
        multiband_path,
        "w",
        driver="GTiff",
        width=2,
        height=2,
        count=2,
        dtype="uint8",
        crs="EPSG:32643",
        transform=from_origin(0, 2, 1, 1),
    ) as dataset:
        dataset.write(np.ones((2, 2, 2), dtype=np.uint8))

    with pytest.raises(ValueError, match="single-band"):
        align_rasters_to_grid(
            [multiband_path], target_crs="EPSG:32643", target_transform=from_origin(0, 2, 1, 1),
            target_width=2, target_height=2,
        )
    with pytest.raises(FileNotFoundError, match="absent.tif"):
        align_rasters_to_grid(
            [tmp_path / "absent.tif"], target_crs="EPSG:32643", target_transform=from_origin(0, 2, 1, 1),
            target_width=2, target_height=2,
        )


def test_reference_without_crs_is_rejected(tmp_path):
    """A reference raster must have a CRS to define a geospatial target grid."""
    source = write_single_band(
        tmp_path / "source.tif", np.ones((2, 2), dtype=np.uint8), transform=from_origin(0, 2, 1, 1)
    )
    reference = write_single_band(
        tmp_path / "reference_no_crs.tif", np.ones((2, 2), dtype=np.uint8), crs=None,
        transform=from_origin(0, 2, 1, 1),
    )

    with pytest.raises(ValueError, match="Reference raster has no CRS"):
        align_rasters_to_grid([source], reference=reference)


def test_nodata_behavior_is_explicit(tmp_path):
    """Source metadata nodata is respected and uncovered target cells get destination nodata."""
    source = write_single_band(
        tmp_path / "with_nodata.tif",
        np.array([[5, 255], [5, 5]], dtype=np.uint8),
        transform=from_origin(0, 20, 10, 10),
        nodata=255,
    )
    reference = write_single_band(
        tmp_path / "larger_reference.tif",
        np.zeros((3, 3), dtype=np.uint8),
        transform=from_origin(-10, 30, 10, 10),
    )

    image, metadata = align_rasters_to_grid([source], reference=reference, resampling="nearest", dst_nodata=-999)

    assert metadata.destination_nodata == -999
    assert image[0, 0, 0] == -999  # Outside the source extent.
    assert 255 not in image  # Source nodata is ignored during reprojection.
