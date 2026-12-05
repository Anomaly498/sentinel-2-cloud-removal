"""Configurable min-max normalization for multi-band satellite images."""

from collections.abc import Sequence

import numpy as np


def _validate_image(image: np.ndarray, name: str) -> np.ndarray:
    """Return an array after checking the expected image layout and dtype."""
    if not isinstance(image, np.ndarray):
        raise TypeError(f"{name} must be a NumPy array")
    if image.ndim != 3:
        raise ValueError(f"{name} must have [channels, height, width] dimensions")
    if any(size <= 0 for size in image.shape):
        raise ValueError(f"{name} must have at least one channel, row, and column")
    if not np.issubdtype(image.dtype, np.number) or np.issubdtype(image.dtype, np.complexfloating):
        raise TypeError(f"{name} must contain real numeric values")
    return image


def _expand_band_parameter(
    parameter: float | Sequence[float] | np.ndarray,
    *,
    name: str,
    channels: int,
    dtype: np.dtype,
) -> np.ndarray:
    """Convert a scalar or one-value-per-band parameter to shape [C, 1, 1]."""
    try:
        values = np.asarray(parameter)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a number or a sequence of numbers") from exc
    if not np.issubdtype(values.dtype, np.number) or np.issubdtype(values.dtype, np.complexfloating):
        raise TypeError(f"{name} must contain real numeric values")
    if values.ndim == 0:
        values = np.full((channels,), values.item())
    elif values.ndim != 1:
        raise ValueError(f"{name} must be a scalar or a one-dimensional per-band sequence")
    elif values.size != channels:
        raise ValueError(f"{name} must contain one value or exactly {channels} per-band values")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} values must be finite")
    return values.astype(dtype, copy=False).reshape(channels, 1, 1)


def _normalization_parameters(
    image: np.ndarray,
    data_min: float | Sequence[float] | np.ndarray,
    data_max: float | Sequence[float] | np.ndarray,
    output_min: float | Sequence[float] | np.ndarray,
    output_max: float | Sequence[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.dtype]:
    """Validate and prepare source and target ranges for each image band."""
    dtype = np.dtype(np.result_type(image.dtype, np.float32))
    channels = image.shape[0]
    low = _expand_band_parameter(data_min, name="data_min", channels=channels, dtype=dtype)
    high = _expand_band_parameter(data_max, name="data_max", channels=channels, dtype=dtype)
    target_low = _expand_band_parameter(output_min, name="output_min", channels=channels, dtype=dtype)
    target_high = _expand_band_parameter(output_max, name="output_max", channels=channels, dtype=dtype)
    if np.any(high < low):
        raise ValueError("data_max must be greater than or equal to data_min for every band")
    if np.any(target_high <= target_low):
        raise ValueError("output_max must be greater than output_min for every band")
    return low, high, target_low, target_high, dtype


def normalize_image(
    image: np.ndarray,
    data_min: float | Sequence[float] | np.ndarray,
    data_max: float | Sequence[float] | np.ndarray,
    output_min: float | Sequence[float] | np.ndarray = 0.0,
    output_max: float | Sequence[float] | np.ndarray = 1.0,
) -> np.ndarray:
    """Apply min-max normalization to a ``[channels, height, width]`` image.

    ``data_min`` and ``data_max`` specify the source range. Each can be a
    scalar shared by all bands or a sequence with one value per channel.
    ``output_min`` and ``output_max`` similarly define the target range and
    default to 0 and 1. Values are mapped linearly and are not clipped, so
    values outside the configured source range remain outside the target
    range. The returned array uses a floating-point dtype.

    A constant source range (where one band's ``data_min == data_max``) maps
    safely to that band's ``output_min``. This avoids division by zero; the
    inverse function maps that constant band back to the configured source
    value.

    Args:
        image: Numeric NumPy array with ``[channels, height, width]`` layout.
        data_min: Shared lower source bound or one lower bound per band.
        data_max: Shared upper source bound or one upper bound per band.
        output_min: Shared lower target bound or one lower bound per band.
        output_max: Shared upper target bound or one upper bound per band.

    Returns:
        A floating-point array with the same shape as ``image``.

    Raises:
        TypeError: If the image or parameters are not real numeric values.
        ValueError: If the image dimensions or parameter lengths/ranges are
            invalid.
    """
    image = _validate_image(image, "image")
    low, high, target_low, target_high, dtype = _normalization_parameters(
        image, data_min, data_max, output_min, output_max
    )
    values = image.astype(dtype, copy=False)
    source_range = high - low
    target_range = target_high - target_low
    safe_source_range = np.where(source_range == 0, 1, source_range)
    normalized = target_low + (values - low) * target_range / safe_source_range
    # A zero-width source range represents a configured constant-value band.
    return np.where(source_range == 0, target_low, normalized).astype(dtype, copy=False)


def inverse_normalize_image(
    image: np.ndarray,
    data_min: float | Sequence[float] | np.ndarray,
    data_max: float | Sequence[float] | np.ndarray,
    output_min: float | Sequence[float] | np.ndarray = 0.0,
    output_max: float | Sequence[float] | np.ndarray = 1.0,
) -> np.ndarray:
    """Map normalized values back to the configured source value ranges.

    Pass the same ``data_min``, ``data_max``, ``output_min``, and
    ``output_max`` values used by :func:`normalize_image`. For ordinary
    non-constant ranges, this reverses the linear mapping. A band configured
    with equal source minimum and maximum is reconstructed as that constant
    value because its normalized values cannot encode any other information.

    Args:
        image: Numeric NumPy array in ``[channels, height, width]`` layout,
            usually returned by :func:`normalize_image`.
        data_min: Shared lower source bound or one lower bound per band.
        data_max: Shared upper source bound or one upper bound per band.
        output_min: Shared lower target bound or one lower bound per band.
        output_max: Shared upper target bound or one upper bound per band.

    Returns:
        A floating-point array with the same shape as ``image``.

    Raises:
        TypeError: If the image or parameters are not real numeric values.
        ValueError: If the image dimensions or parameter lengths/ranges are
            invalid.
    """
    image = _validate_image(image, "image")
    low, high, target_low, target_high, dtype = _normalization_parameters(
        image, data_min, data_max, output_min, output_max
    )
    values = image.astype(dtype, copy=False)
    source_range = high - low
    target_range = target_high - target_low
    safe_target_range = np.where(target_range == 0, 1, target_range)
    restored = low + (values - target_low) * source_range / safe_target_range
    return np.where(source_range == 0, low, restored).astype(dtype, copy=False)
