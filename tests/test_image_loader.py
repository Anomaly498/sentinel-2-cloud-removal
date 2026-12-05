"""Tests for raster loading using small temporary synthetic GeoTIFFs."""

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from src.data.image_loader import RasterLoadError, load_raster_image


@pytest.fixture
def synthetic_raster(tmp_path):
    """Create a tiny three-band raster with known values and georeferencing."""
    path = tmp_path / "synthetic.tif"
    transform = from_origin(500_000, 4_100_000, 10, 20)
    pixels = np.stack(
        [
            np.full((3, 5), band_value, dtype=np.uint16)
            for band_value in (11, 22, 33)
        ]
    )
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=5,
        height=3,
        count=3,
        dtype=pixels.dtype,
        crs="EPSG:32643",
        transform=transform,
    ) as dataset:
        dataset.write(pixels)
    return path, pixels, transform


def test_loads_all_bands_in_channels_height_width_order(synthetic_raster):
    """Loading without a selection returns all source bands in source order."""
    path, expected, transform = synthetic_raster

    image, metadata = load_raster_image(path)

    assert image.shape == (3, 3, 5)
    np.testing.assert_array_equal(image, expected)
    assert metadata.crs.to_string() == "EPSG:32643"
    assert metadata.transform == transform
    assert (metadata.width, metadata.height, metadata.band_count) == (5, 3, 3)
    assert metadata.resolution == (10.0, 20.0)
    assert metadata.selected_bands == (1, 2, 3)
    assert metadata.band_dimensions == ((5, 3), (5, 3), (5, 3))


def test_band_selection_preserves_requested_order(synthetic_raster):
    """Selected 1-based indexes determine output channel order."""
    path, expected, _ = synthetic_raster

    image, metadata = load_raster_image(path, bands=(3, 1))

    assert image.shape == (2, 3, 5)
    np.testing.assert_array_equal(image, expected[[2, 0]])
    assert metadata.band_count == 3
    assert metadata.selected_bands == (3, 1)


@pytest.mark.parametrize("bands", [(0,), (4,), (), (1, 1)])
def test_invalid_band_indexes_raise_value_error(synthetic_raster, bands):
    """Out-of-range, empty, or duplicate selections are rejected clearly."""
    path, _, _ = synthetic_raster

    with pytest.raises(ValueError):
        load_raster_image(path, bands=bands)


def test_missing_file_raises_file_not_found(tmp_path):
    """A missing source path raises FileNotFoundError with its path."""
    missing_path = tmp_path / "absent.tif"

    with pytest.raises(FileNotFoundError, match="absent.tif"):
        load_raster_image(missing_path)


def test_unreadable_file_raises_clear_raster_error(tmp_path):
    """An existing non-raster file is reported as a raster read failure."""
    invalid_path = tmp_path / "not_a_raster.tif"
    invalid_path.write_text("not a raster", encoding="utf-8")

    with pytest.raises(RasterLoadError, match="Could not read raster file"):
        load_raster_image(invalid_path)
