"""Synthetic-array tests for image reconstruction quality metrics."""

import numpy as np
import pytest

from src.evaluation.metrics import (
    calculate_all_metrics,
    calculate_mae,
    calculate_psnr,
    calculate_ssim,
)


def test_identical_images_have_zero_mae_infinite_psnr_and_unit_ssim():
    """Perfect reconstruction has explicit conventional metric values."""
    image = np.arange(64, dtype=np.float32).reshape(8, 8)

    assert calculate_mae(image, image.copy()) == 0.0
    assert np.isposinf(calculate_psnr(image, image.copy(), data_range=63))
    assert calculate_ssim(image, image.copy(), data_range=63) == pytest.approx(1.0)


def test_metrics_match_known_pixel_differences():
    """MAE and PSNR use the expected formulas for known differences."""
    reference = np.zeros((8, 8), dtype=np.float64)
    reconstructed = np.ones((8, 8), dtype=np.float64)

    assert calculate_mae(reference, reconstructed) == pytest.approx(1.0)
    assert calculate_psnr(reference, reconstructed, data_range=2) == pytest.approx(10 * np.log10(4))
    assert calculate_ssim(reference, reconstructed, data_range=2) < 1.0


def test_combined_metrics_returns_named_values():
    """Combined output has clear metric keys and expected values."""
    reference = np.zeros((8, 8), dtype=np.float32)
    reconstructed = np.zeros_like(reference)
    reconstructed[0, 0] = 1

    results = calculate_all_metrics(reference, reconstructed, data_range=1)

    assert set(results) == {"mae", "psnr", "ssim"}
    assert results["mae"] == pytest.approx(1 / 64)
    assert results["psnr"] == pytest.approx(10 * np.log10(64))
    assert -1 <= results["ssim"] <= 1


def test_shape_mismatch_is_rejected_without_broadcasting():
    """Different shapes are rejected rather than broadcast or resized."""
    with pytest.raises(ValueError, match="shapes must match exactly"):
        calculate_mae(np.zeros((8, 8)), np.zeros((1, 8, 8)))
    with pytest.raises(ValueError, match="shapes must match exactly"):
        calculate_psnr(np.zeros((8, 8)), np.zeros((8, 7)), data_range=1)


@pytest.mark.parametrize("shape", [(0, 8), (8, 0), (2, 0, 8)])
def test_empty_image_dimensions_are_rejected(shape):
    """Arrays with any empty axis are invalid inputs."""
    image = np.empty(shape, dtype=np.float32)
    with pytest.raises(ValueError, match="empty dimensions"):
        calculate_mae(image, image.copy())


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_nonfinite_pixels_are_rejected(bad_value):
    """NaN and both signs of infinity are rejected for either image."""
    reference = np.zeros((8, 8), dtype=np.float32)
    reconstructed = reference.copy()
    reconstructed[2, 3] = bad_value
    with pytest.raises(ValueError, match="NaN or infinite"):
        calculate_mae(reference, reconstructed)


@pytest.mark.parametrize("data_range", [0, -1, np.nan, np.inf])
def test_invalid_data_ranges_are_rejected(data_range):
    """PSNR and SSIM require an explicit finite positive range."""
    image = np.zeros((8, 8), dtype=np.float32)
    with pytest.raises(ValueError, match="data_range"):
        calculate_psnr(image, image, data_range=data_range)
    with pytest.raises(ValueError, match="data_range"):
        calculate_ssim(image, image, data_range=data_range)


def test_non_numeric_and_complex_images_are_rejected():
    """Only real numeric NumPy arrays are accepted."""
    with pytest.raises(TypeError, match="NumPy arrays"):
        calculate_mae([[0, 1]], np.array([[0, 1]]))
    with pytest.raises(TypeError, match="real numeric"):
        calculate_mae(np.array([[0 + 1j]]), np.array([[0 + 1j]]))
    with pytest.raises(TypeError, match="real numeric"):
        calculate_mae(np.array([[True, False]]), np.array([[True, False]]))


def test_channel_first_ssim_is_mean_of_independent_channel_scores():
    """Multichannel SSIM evaluates each channel separately then averages."""
    reference = np.zeros((2, 8, 8), dtype=np.float32)
    reconstructed = reference.copy()
    reconstructed[1, 3:5, 3:5] = 1

    combined = calculate_ssim(reference, reconstructed, data_range=1)
    first = calculate_ssim(reference[0], reconstructed[0], data_range=1)
    second = calculate_ssim(reference[1], reconstructed[1], data_range=1)

    assert combined == pytest.approx((first + second) / 2)


def test_ssim_requires_window_to_fit_and_allows_explicit_smaller_window():
    """The default window is not silently shrunk for small images."""
    image = np.zeros((5, 5), dtype=np.float32)
    with pytest.raises(ValueError, match="cannot exceed"):
        calculate_ssim(image, image, data_range=1)
    assert calculate_ssim(image, image, data_range=1, window_size=5) == pytest.approx(1.0)


@pytest.mark.parametrize("window_size", [2, 4, 0])
def test_ssim_rejects_invalid_windows(window_size):
    """SSIM windows must be odd and at least three pixels wide."""
    image = np.zeros((8, 8), dtype=np.float32)
    with pytest.raises(ValueError, match="odd integer"):
        calculate_ssim(image, image, data_range=1, window_size=window_size)
