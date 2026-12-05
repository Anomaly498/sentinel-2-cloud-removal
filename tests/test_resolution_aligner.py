"""Tests for synthetic-array raster band resizing and alignment."""

import numpy as np
import pytest

from src.data.resolution_aligner import resize_raster_bands


@pytest.mark.parametrize("method", ["nearest", "bilinear"])
def test_output_dimensions_match_requested_size(method):
    """Both supported methods return the configured spatial dimensions."""
    image = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)

    result = resize_raster_bands(image, target_height=6, target_width=5, method=method)

    assert result.shape == (2, 6, 5)


def test_nearest_neighbor_preserves_channel_order_and_values():
    """Nearest resampling keeps distinct band values and integer dtype."""
    image = np.stack(
        [
            np.full((2, 2), 10, dtype=np.uint16),
            np.full((2, 2), 20, dtype=np.uint16),
            np.full((2, 2), 30, dtype=np.uint16),
        ]
    )

    result = resize_raster_bands(image, 4, 3, method="nearest")

    assert result.dtype == image.dtype
    assert result[:, 0, 0].tolist() == [10, 20, 30]
    np.testing.assert_array_equal(result[0], np.full((4, 3), 10, dtype=np.uint16))


def test_bilinear_interpolation_preserves_channels_and_constant_values():
    """Bilinear interpolation keeps constant per-band values independent."""
    image = np.stack(
        [
            np.full((2, 2), 2, dtype=np.uint8),
            np.full((2, 2), 8, dtype=np.uint8),
        ]
    )

    result = resize_raster_bands(image, 5, 3, method="bilinear")

    assert np.issubdtype(result.dtype, np.floating)
    np.testing.assert_allclose(result[0], 2.0)
    np.testing.assert_allclose(result[1], 8.0)


def test_nearest_and_bilinear_methods_are_accepted():
    """Each supported method returns a correctly shaped array."""
    image = np.array([[[0.0, 10.0], [20.0, 30.0]]])

    nearest = resize_raster_bands(image, 3, 3, method="nearest")
    bilinear = resize_raster_bands(image, 3, 3, method="bilinear")

    assert nearest.shape == bilinear.shape == (1, 3, 3)
    assert bilinear[0, 1, 1] == pytest.approx(15.0)


@pytest.mark.parametrize(
    "image, height, width, method, error",
    [
        ([[1, 2]], 2, 2, "nearest", TypeError),
        (np.ones((2, 3)), 2, 2, "nearest", ValueError),
        (np.ones((1, 3, 3), dtype=object), 2, 2, "nearest", TypeError),
        (np.ones((1, 3, 3)), 0, 2, "nearest", ValueError),
        (np.ones((1, 3, 3)), 2, -1, "nearest", ValueError),
        (np.ones((1, 3, 3)), 2, 2, "cubic", ValueError),
    ],
)
def test_invalid_inputs_are_rejected(image, height, width, method, error):
    """Invalid array layouts, dimensions, dtypes, and methods raise errors."""
    with pytest.raises(error):
        resize_raster_bands(image, height, width, method=method)
