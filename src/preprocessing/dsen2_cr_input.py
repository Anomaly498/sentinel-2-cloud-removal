"""Input preparation specific to the pretrained DSen2-CR no-SAR model."""

from collections.abc import Sequence

import numpy as np


# SEN12MS-CR dataset metadata lists the Sentinel-2 channels in this order.
# Band order cannot be inferred from a bare NumPy array, so callers that have
# band labels can pass them for an explicit check.
DSEN2_CR_BAND_ORDER = (
    "B01", "B02", "B03", "B04", "B05", "B06", "B07",
    "B08", "B8A", "B09", "B10", "B11", "B12",
)
DSEN2_CR_CHANNEL_COUNT = len(DSEN2_CR_BAND_ORDER)


def preprocess_dsen2_cr_optical(
    image: np.ndarray,
    *,
    channel_axis: int = -1,
    band_names: Sequence[str] | None = None,
) -> np.ndarray:
    """Prepare a 13-band optical image for the pretrained no-SAR checkpoint.

    The original DSen2-CR optical transform is exactly
    ``clip(image, 0, 10000) / 2000``. This function casts the clipped values
    to ``float32`` before division, preserves channel order, and returns
    channel-first ``[13, height, width]`` data. It does not use the generic
    min-max normalizer, whose default range and no-clipping behavior differ.

    The accepted band order for SEN12MS-CR is available as
    :data:`DSEN2_CR_BAND_ORDER`. A raw array carries no band labels; when
    ``band_names`` are available, they are checked exactly against that order.

    Args:
        image: Real numeric NumPy array with exactly three dimensions. The
            channel axis must contain 13 channels.
        channel_axis: Axis containing channels: ``0`` for ``[C,H,W]``, or
            ``-1``/``2`` for ``[H,W,C]``. Defaults to the project's current
            HWC sample-array format.
        band_names: Optional ordered channel labels. If provided, they must
            equal :data:`DSEN2_CR_BAND_ORDER`.

    Returns:
        Contiguous ``float32`` array shaped ``[13, height, width]`` with
        finite values in ``[0, 5]`` and the input channel order preserved.

    Raises:
        TypeError: If the image, channel axis, or band labels have an invalid
            type, or the image dtype is not real numeric.
        ValueError: If the array dimensions, channel count, axis, labels, or
            pixel values are invalid.
    """
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a NumPy array")
    if image.ndim != 3:
        raise ValueError("image must be a 3-D array in [H, W, C] or [C, H, W] layout")
    if any(dimension <= 0 for dimension in image.shape):
        raise ValueError("image dimensions must all be greater than zero")
    if (
        not np.issubdtype(image.dtype, np.number)
        or np.issubdtype(image.dtype, np.complexfloating)
        or np.issubdtype(image.dtype, np.bool_)
    ):
        raise TypeError("image must contain real numeric values")
    if not np.isfinite(image).all():
        raise ValueError("image contains NaN or infinite values")
    if not isinstance(channel_axis, int) or isinstance(channel_axis, bool):
        raise TypeError("channel_axis must be 0, -1, or 2")
    if channel_axis not in (0, -1, 2):
        raise ValueError("channel_axis must be 0 for CHW or -1/2 for HWC")
    normalized_axis = 0 if channel_axis == 0 else 2
    if image.shape[normalized_axis] != DSEN2_CR_CHANNEL_COUNT:
        raise ValueError(
            f"DSen2-CR requires exactly {DSEN2_CR_CHANNEL_COUNT} optical channels; "
            f"got {image.shape[normalized_axis]}"
        )
    if band_names is not None:
        if isinstance(band_names, (str, bytes)) or not isinstance(band_names, Sequence):
            raise TypeError("band_names must be an ordered sequence of channel labels")
        actual_order = tuple(band_names)
        if actual_order != DSEN2_CR_BAND_ORDER:
            raise ValueError(
                "band_names must match the DSen2-CR SEN12MS-CR order "
                f"{DSEN2_CR_BAND_ORDER}; got {actual_order}"
            )

    channel_first = image if normalized_axis == 0 else np.moveaxis(image, 2, 0)
    clipped_float = np.clip(channel_first, 0, 10000).astype(np.float32, copy=False)
    return np.ascontiguousarray(clipped_float / np.float32(2000.0), dtype=np.float32)


__all__ = [
    "DSEN2_CR_BAND_ORDER",
    "DSEN2_CR_CHANNEL_COUNT",
    "preprocess_dsen2_cr_optical",
]
