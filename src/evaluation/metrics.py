"""Image-reconstruction metrics for NumPy grayscale and channel-first arrays."""

from math import inf, log10
from numbers import Integral, Real

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def _validate_image_pair(
    reference: np.ndarray,
    reconstructed: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate an image pair and convert it to float64 for safe arithmetic."""
    if not isinstance(reference, np.ndarray) or not isinstance(reconstructed, np.ndarray):
        raise TypeError("reference and reconstructed must both be NumPy arrays")
    if reference.ndim not in (2, 3) or reconstructed.ndim not in (2, 3):
        raise ValueError("images must be 2-D [height, width] or 3-D [channels, height, width]")
    if reference.shape != reconstructed.shape:
        raise ValueError(
            f"reference and reconstructed shapes must match exactly; "
            f"got {reference.shape} and {reconstructed.shape}"
        )
    if any(size <= 0 for size in reference.shape):
        raise ValueError("images must not contain empty dimensions")
    for name, image in (("reference", reference), ("reconstructed", reconstructed)):
        if (
            not np.issubdtype(image.dtype, np.number)
            or np.issubdtype(image.dtype, np.complexfloating)
            or np.issubdtype(image.dtype, np.bool_)
        ):
            raise TypeError(f"{name} must contain real numeric values")
        if not np.isfinite(image).all():
            raise ValueError(f"{name} contains NaN or infinite values")
    return reference.astype(np.float64, copy=False), reconstructed.astype(np.float64, copy=False)


def _validate_data_range(data_range: Real) -> float:
    """Require an explicit finite, positive data range."""
    if not isinstance(data_range, Real) or isinstance(data_range, bool):
        raise TypeError("data_range must be a real numeric scalar")
    if not np.isfinite(data_range) or data_range <= 0:
        raise ValueError("data_range must be finite and greater than zero")
    return float(data_range)


def _validate_ssim_window(
    window_size: int,
    sigma: float,
    height: int,
    width: int,
) -> tuple[int, float]:
    """Validate Gaussian-window settings against one channel's dimensions."""
    if not isinstance(window_size, Integral) or isinstance(window_size, (bool, np.bool_)):
        raise TypeError("window_size must be an integer")
    if window_size < 3 or window_size % 2 == 0:
        raise ValueError("window_size must be an odd integer of at least 3")
    if window_size > min(height, width):
        raise ValueError(
            f"window_size ({window_size}) cannot exceed the image dimensions ({height}, {width})"
        )
    if not isinstance(sigma, Real) or isinstance(sigma, bool):
        raise TypeError("sigma must be a real numeric scalar")
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be finite and greater than zero")
    return int(window_size), float(sigma)


def calculate_mae(reference: np.ndarray, reconstructed: np.ndarray) -> float:
    """Return the mean absolute error across all image pixels and channels.

    Args:
        reference: Cloud-free reference image, 2-D ``[H, W]`` or channel-first
            3-D ``[C, H, W]`` NumPy array.
        reconstructed: Reconstructed array with exactly the same shape.

    Returns:
        A Python float equal to ``mean(abs(reference - reconstructed))``.

    Raises:
        TypeError: If either input is not a NumPy array with a real numeric dtype.
        ValueError: If shapes differ, an axis is empty, or values are non-finite.
    """
    reference_values, reconstructed_values = _validate_image_pair(reference, reconstructed)
    return float(np.mean(np.abs(reference_values - reconstructed_values)))


def calculate_psnr(
    reference: np.ndarray,
    reconstructed: np.ndarray,
    *,
    data_range: Real,
) -> float:
    """Return peak signal-to-noise ratio using the caller's explicit data range.

    The calculation is ``10 * log10(data_range**2 / MSE)``. If the arrays are
    identical, MSE is zero and this function returns positive infinity. That
    is the conventional mathematical PSNR value for a perfect reconstruction;
    callers can detect this case with ``math.isinf`` or ``numpy.isinf``.

    Args:
        reference: Cloud-free reference image, either ``[H, W]`` or ``[C,H,W]``.
        reconstructed: Reconstructed image with exactly the same shape.
        data_range: Explicit positive difference between the maximum and
            minimum possible image values for this comparison. It is not
            inferred from either input array.

    Returns:
        PSNR in decibels as a Python float, or positive infinity for identical
        images.

    Raises:
        TypeError: If arrays or ``data_range`` have unsupported types.
        ValueError: If shapes/data values are invalid or ``data_range`` is not
            finite and positive.
    """
    data_range = _validate_data_range(data_range)
    reference_values, reconstructed_values = _validate_image_pair(reference, reconstructed)
    mean_squared_error = float(np.mean(np.square(reference_values - reconstructed_values)))
    if mean_squared_error == 0:
        return inf
    return float(10.0 * log10((data_range * data_range) / mean_squared_error))


def _gaussian_kernel(window_size: int, sigma: float) -> np.ndarray:
    """Build a normalized square 2-D Gaussian weighting window."""
    radius = window_size // 2
    coordinates = np.arange(-radius, radius + 1, dtype=np.float64)
    one_dimensional = np.exp(-(coordinates**2) / (2.0 * sigma**2))
    one_dimensional /= one_dimensional.sum()
    return np.outer(one_dimensional, one_dimensional)


def _single_channel_ssim(
    reference: np.ndarray,
    reconstructed: np.ndarray,
    *,
    data_range: float,
    window_size: int,
    sigma: float,
) -> float:
    """Calculate Gaussian-window SSIM for one 2-D image channel."""
    kernel = _gaussian_kernel(window_size, sigma)
    reference_windows = sliding_window_view(reference, (window_size, window_size))
    reconstructed_windows = sliding_window_view(reconstructed, (window_size, window_size))

    reference_mean = np.sum(reference_windows * kernel, axis=(-2, -1))
    reconstructed_mean = np.sum(reconstructed_windows * kernel, axis=(-2, -1))
    reference_second_moment = np.sum(reference_windows**2 * kernel, axis=(-2, -1))
    reconstructed_second_moment = np.sum(reconstructed_windows**2 * kernel, axis=(-2, -1))
    cross_moment = np.sum(reference_windows * reconstructed_windows * kernel, axis=(-2, -1))

    reference_variance = np.maximum(reference_second_moment - reference_mean**2, 0.0)
    reconstructed_variance = np.maximum(reconstructed_second_moment - reconstructed_mean**2, 0.0)
    covariance = cross_moment - reference_mean * reconstructed_mean

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    numerator = (2 * reference_mean * reconstructed_mean + c1) * (2 * covariance + c2)
    denominator = (
        (reference_mean**2 + reconstructed_mean**2 + c1)
        * (reference_variance + reconstructed_variance + c2)
    )
    return float(np.clip(np.mean(numerator / denominator), -1.0, 1.0))


def calculate_ssim(
    reference: np.ndarray,
    reconstructed: np.ndarray,
    *,
    data_range: Real,
    window_size: int = 7,
    sigma: Real = 1.5,
) -> float:
    """Return Gaussian-window SSIM, averaging channels for channel-first input.

    This NumPy implementation uses a normalized 2-D Gaussian window and the
    standard SSIM constants ``K1=0.01`` and ``K2=0.03``. It calculates means,
    variances, and covariance over valid windows (no padded border windows),
    then averages the SSIM map. A 2-D image produces one score. A ``[C,H,W]``
    image is evaluated channel by channel and the returned score is the
    arithmetic mean of those channel scores; channels are not mixed together.

    The default Gaussian window is 7 by 7 pixels with ``sigma=1.5``. The
    dimensions of each channel must be at least ``window_size``. For small
    images, callers may explicitly choose a smaller odd window, but it must be
    at least 3. ``data_range`` is always required and is never inferred from
    the image values.

    Args:
        reference: Cloud-free reference image, 2-D ``[H,W]`` or channel-first
            3-D ``[C,H,W]`` NumPy array.
        reconstructed: Reconstructed image with exactly the same shape.
        data_range: Explicit finite positive dynamic range for the metric.
        window_size: Odd Gaussian-window side length, default 7.
        sigma: Positive Gaussian standard deviation in pixels, default 1.5.

    Returns:
        A Python float; for multichannel input this is the mean of per-channel
        SSIM scores.

    Raises:
        TypeError: If arrays, data range, or window parameters have unsupported
            types.
        ValueError: If shapes/data values are invalid, the data range is
            invalid, or the window does not fit the image dimensions.
    """
    data_range = _validate_data_range(data_range)
    reference_values, reconstructed_values = _validate_image_pair(reference, reconstructed)
    height, width = reference_values.shape[-2:]
    window_size, sigma = _validate_ssim_window(window_size, sigma, height, width)

    if reference_values.ndim == 2:
        return _single_channel_ssim(
            reference_values,
            reconstructed_values,
            data_range=data_range,
            window_size=window_size,
            sigma=sigma,
        )
    channel_scores = [
        _single_channel_ssim(
            reference_values[channel],
            reconstructed_values[channel],
            data_range=data_range,
            window_size=window_size,
            sigma=sigma,
        )
        for channel in range(reference_values.shape[0])
    ]
    return float(np.mean(channel_scores))


def calculate_all_metrics(
    reference: np.ndarray,
    reconstructed: np.ndarray,
    *,
    data_range: Real,
    window_size: int = 7,
    sigma: Real = 1.5,
) -> dict[str, float]:
    """Calculate MAE, PSNR, and SSIM with one shared explicit data range.

    Args:
        reference: Cloud-free reference image, 2-D or channel-first 3-D array.
        reconstructed: Reconstructed image with exactly the same shape.
        data_range: Explicit finite positive range used by PSNR and SSIM.
        window_size: Odd Gaussian-window side length for SSIM, default 7.
        sigma: Positive Gaussian standard deviation for SSIM, default 1.5.

    Returns:
        Dictionary with keys ``"mae"``, ``"psnr"``, and ``"ssim"`` and
        Python-float values. ``psnr`` is positive infinity for identical
        images, as documented by :func:`calculate_psnr`.

    Raises:
        TypeError: If inputs or metric parameters have unsupported types.
        ValueError: If images or metric parameters are invalid.
    """
    return {
        "mae": calculate_mae(reference, reconstructed),
        "psnr": calculate_psnr(reference, reconstructed, data_range=data_range),
        "ssim": calculate_ssim(
            reference,
            reconstructed,
            data_range=data_range,
            window_size=window_size,
            sigma=sigma,
        ),
    }
