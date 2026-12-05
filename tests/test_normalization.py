"""Unit tests for configurable multi-band image normalization."""

import numpy as np
import pytest

from src.data.normalization import inverse_normalize_image, normalize_image


def test_normalize_maps_configured_source_range_to_zero_one():
    """Values at source endpoints map to 0 and 1 by default."""
    image = np.array([[[0, 50], [100, 25]]], dtype=np.uint16)

    normalized = normalize_image(image, data_min=0, data_max=100)

    assert normalized.shape == image.shape
    assert np.issubdtype(normalized.dtype, np.floating)
    np.testing.assert_allclose(normalized, [[[0.0, 0.5], [1.0, 0.25]]])


def test_inverse_normalization_restores_values():
    """Inverse normalization recovers values for non-constant ranges."""
    image = np.array([[[10.0, 20.0], [30.0, 40.0]]], dtype=np.float32)

    normalized = normalize_image(image, data_min=10, data_max=40, output_min=-1, output_max=1)
    restored = inverse_normalize_image(
        normalized, data_min=10, data_max=40, output_min=-1, output_max=1
    )

    np.testing.assert_allclose(restored, image, rtol=1e-6, atol=1e-6)


def test_per_band_parameters_support_multiple_bands():
    """Each channel can use an independent source range and target range."""
    image = np.array(
        [
            [[0.0, 5.0]],
            [[100.0, 200.0]],
            [[-10.0, 10.0]],
        ],
        dtype=np.float32,
    )

    normalized = normalize_image(
        image,
        data_min=[0, 100, -10],
        data_max=[10, 300, 10],
        output_min=[0, -1, 0],
        output_max=[1, 1, 2],
    )

    np.testing.assert_allclose(normalized[:, 0, :], [[0.0, 0.5], [-1.0, 0.0], [0.0, 2.0]])


def test_constant_source_band_is_safe_and_invertible():
    """Equal source bounds do not divide by zero and invert to the constant."""
    image = np.full((2, 2, 3), 7.0, dtype=np.float32)

    normalized = normalize_image(image, data_min=[7, 0], data_max=[7, 10])
    restored = inverse_normalize_image(normalized, data_min=[7, 0], data_max=[7, 10])

    assert np.isfinite(normalized).all()
    np.testing.assert_allclose(normalized[0], 0.0)
    np.testing.assert_allclose(restored[0], 7.0)


@pytest.mark.parametrize(
    ("image", "data_min", "data_max", "error"),
    [
        (np.zeros((4, 4)), 0, 1, ValueError),  # Missing channel dimension.
        (np.zeros((1, 0, 4)), 0, 1, ValueError),  # Empty spatial dimension.
        (np.zeros((1, 2, 2), dtype=object), 0, 1, TypeError),
        (np.zeros((2, 2, 2)), [0], [1], ValueError),  # Wrong parameter length.
        (np.zeros((1, 2, 2)), 2, 1, ValueError),  # Reversed source range.
        (np.zeros((1, 2, 2)), 0, 1, TypeError),  # Non-array input is checked below separately.
    ],
)
def test_invalid_inputs_and_parameters_are_rejected(image, data_min, data_max, error):
    """Malformed image shapes, dtypes, and ranges produce clear exceptions."""
    if error is TypeError and image.dtype != object:
        with pytest.raises(TypeError):
            normalize_image([[1, 2]], data_min, data_max)
    else:
        with pytest.raises(error):
            normalize_image(image, data_min, data_max)


def test_target_range_must_have_positive_width():
    """An output range that cannot be inverted is rejected."""
    image = np.ones((1, 2, 2), dtype=np.float32)

    with pytest.raises(ValueError, match="output_max"):
        normalize_image(image, 0, 1, output_min=2, output_max=2)
