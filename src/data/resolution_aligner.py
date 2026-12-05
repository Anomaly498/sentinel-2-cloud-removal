"""Resize stacked multi-band arrays to a common pixel dimensions."""

from numbers import Integral

import numpy as np


def _positive_dimension(value: object, name: str) -> int:
    """Validate and return one positive integer dimension."""
    if not isinstance(value, Integral) or isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer")
    if value <= 0:
        raise ValueError(f"{name} must be greater than zero")
    return int(value)


def resize_raster_bands(
    image: np.ndarray,
    target_height: int,
    target_width: int,
    method: str = "bilinear",
) -> np.ndarray:
    """Resize each band of a stacked raster to the requested dimensions.

    This operation is a pixel-grid resize. It assumes the input bands already
    cover the same geographic extent and differ only in their pixel dimensions.
    It does not inspect CRS or geotransform metadata. True geospatial alignment
    between separate rasters requires reprojection using each raster's CRS and
    transform before combining the bands.

    Args:
        image: Real numeric NumPy array with shape
            ``[channels, height, width]``.
        target_height: Desired output height in pixels.
        target_width: Desired output width in pixels.
        method: ``"nearest"`` to select the nearest source pixel, or
            ``"bilinear"`` to interpolate from neighboring pixels. The
            default is bilinear.

    Returns:
        A NumPy array with shape
        ``[channels, target_height, target_width]``. Channel order is
        unchanged. Nearest-neighbor output preserves the input dtype;
        bilinear output uses a floating-point dtype to retain interpolated
        values.

    Raises:
        TypeError: If the image is not a NumPy array, contains non-real
            numeric values, or target dimensions are not integers.
        ValueError: If the image dimensions, target dimensions, or resampling
            method are invalid.
    """
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a NumPy array")
    if image.ndim != 3:
        raise ValueError("image must have [channels, height, width] dimensions")
    if any(size <= 0 for size in image.shape):
        raise ValueError("image must have at least one channel, row, and column")
    if not np.issubdtype(image.dtype, np.number) or np.issubdtype(image.dtype, np.complexfloating):
        raise TypeError("image must contain real numeric values")

    target_height = _positive_dimension(target_height, "target_height")
    target_width = _positive_dimension(target_width, "target_width")
    if not isinstance(method, str):
        raise TypeError("method must be 'nearest' or 'bilinear'")
    method = method.lower()
    if method not in {"nearest", "bilinear"}:
        raise ValueError("method must be 'nearest' or 'bilinear'")

    _, source_height, source_width = image.shape
    if method == "nearest":
        # Map each output pixel center to the source pixel containing it.
        row_indices = np.minimum(
            ((np.arange(target_height) + 0.5) * source_height / target_height).astype(np.intp),
            source_height - 1,
        )
        column_indices = np.minimum(
            ((np.arange(target_width) + 0.5) * source_width / target_width).astype(np.intp),
            source_width - 1,
        )
        return image[:, row_indices[:, None], column_indices[None, :]]

    output_dtype = np.dtype(np.result_type(image.dtype, np.float32))
    source = image.astype(output_dtype, copy=False)
    source_y = (np.arange(target_height) + 0.5) * source_height / target_height - 0.5
    source_x = (np.arange(target_width) + 0.5) * source_width / target_width - 0.5
    y0_raw = np.floor(source_y).astype(np.intp)
    x0_raw = np.floor(source_x).astype(np.intp)
    y_weight = (source_y - y0_raw).reshape(1, target_height, 1)
    x_weight = (source_x - x0_raw).reshape(1, 1, target_width)
    y0 = np.clip(y0_raw, 0, source_height - 1)
    y1 = np.clip(y0_raw + 1, 0, source_height - 1)
    x0 = np.clip(x0_raw, 0, source_width - 1)
    x1 = np.clip(x0_raw + 1, 0, source_width - 1)

    top_left = source[:, y0[:, None], x0[None, :]]
    top_right = source[:, y0[:, None], x1[None, :]]
    bottom_left = source[:, y1[:, None], x0[None, :]]
    bottom_right = source[:, y1[:, None], x1[None, :]]
    top = top_left * (1 - x_weight) + top_right * x_weight
    bottom = bottom_left * (1 - x_weight) + bottom_right * x_weight
    resized = top * (1 - y_weight) + bottom * y_weight
    return resized.astype(output_dtype, copy=False)
