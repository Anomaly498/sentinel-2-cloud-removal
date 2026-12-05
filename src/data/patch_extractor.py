"""Extract fixed-size patches from multi-band NumPy images."""

from numbers import Integral

import numpy as np


def _positive_integer(value: object, name: str) -> int:
    """Validate and convert one positive integer setting."""
    if not isinstance(value, Integral) or isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer")
    if value <= 0:
        raise ValueError(f"{name} must be greater than zero")
    return int(value)


def _parse_stride(
    stride: int | tuple[int, int] | None,
    patch_height: int,
    patch_width: int,
) -> tuple[int, int]:
    """Return validated vertical and horizontal stride values."""
    if stride is None:
        return patch_height, patch_width
    if isinstance(stride, Integral) and not isinstance(stride, (bool, np.bool_)):
        stride_height = stride_width = _positive_integer(stride, "stride")
    elif isinstance(stride, (tuple, list)) and len(stride) == 2:
        stride_height = _positive_integer(stride[0], "stride height")
        stride_width = _positive_integer(stride[1], "stride width")
    else:
        raise TypeError("stride must be a positive integer, a (height, width) pair, or None")

    if stride_height > patch_height or stride_width > patch_width:
        raise ValueError("stride cannot exceed the matching patch dimension; that would leave gaps")
    return stride_height, stride_width


def _padded_length(length: int, patch_length: int, stride: int) -> int:
    """Compute a padded dimension aligned to the regular stride grid."""
    if length < patch_length:
        return patch_length
    remainder = (length - patch_length) % stride
    return length + ((stride - remainder) % stride)


def extract_patches(
    image: np.ndarray,
    patch_height: int,
    patch_width: int | None = None,
    stride: int | tuple[int, int] | None = None,
) -> np.ndarray:
    """Split a ``[channels, height, width]`` image into fixed-size patches.

    If ``patch_width`` is omitted, square patches are produced. By default,
    stride equals patch size, creating non-overlapping patches. A smaller
    stride creates overlapping patches and can be supplied as one integer or
    as ``(vertical_stride, horizontal_stride)``.

    To ensure that no edge region is silently dropped, the image is padded on
    its bottom and right edges using the nearest edge pixel. Padding extends
    each spatial dimension just enough to fit a full, regular stride grid. A
    stride larger than its patch dimension is rejected because it would leave
    uncovered gaps inside the image.

    Args:
        image: Real numeric NumPy array in ``[channels, height, width]`` order.
        patch_height: Positive patch height in pixels.
        patch_width: Positive patch width in pixels. Defaults to
            ``patch_height`` for square patches.
        stride: Positive stride in pixels, shared across both axes, or a pair
            ``(vertical, horizontal)``. Defaults to non-overlapping patches.

    Returns:
        A NumPy array with shape
        ``[number_of_patches, channels, patch_height, patch_width]``. Patch
        ordering is row-major: left to right, then top to bottom. Channel order
        and the source pixel values are preserved; only padded edge pixels are
        repeated when needed.

    Raises:
        TypeError: If ``image`` is not a NumPy array, its dtype is not real
            numeric, or a size/stride is not an integer.
        ValueError: If the image dimensions or patch/stride values are invalid.
    """
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a NumPy array")
    if image.ndim != 3:
        raise ValueError("image must have [channels, height, width] dimensions")
    if any(size <= 0 for size in image.shape):
        raise ValueError("image must have at least one channel, row, and column")
    if not np.issubdtype(image.dtype, np.number) or np.issubdtype(image.dtype, np.complexfloating):
        raise TypeError("image must contain real numeric values")

    patch_height = _positive_integer(patch_height, "patch_height")
    patch_width = patch_height if patch_width is None else _positive_integer(patch_width, "patch_width")
    stride_height, stride_width = _parse_stride(stride, patch_height, patch_width)

    channels, height, width = image.shape
    padded_height = _padded_length(height, patch_height, stride_height)
    padded_width = _padded_length(width, patch_width, stride_width)
    padding = ((0, 0), (0, padded_height - height), (0, padded_width - width))
    padded_image = np.pad(image, padding, mode="edge")

    patches = [
        padded_image[:, top : top + patch_height, left : left + patch_width]
        for top in range(0, padded_height - patch_height + 1, stride_height)
        for left in range(0, padded_width - patch_width + 1, stride_width)
    ]
    # The positive-dimension and valid-stride checks guarantee at least one patch.
    return np.stack(patches, axis=0)
