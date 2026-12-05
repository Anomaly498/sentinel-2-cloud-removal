"""Load, validate, align, resize, and patch categorical cloud masks."""

from numbers import Real
from pathlib import Path

import numpy as np
import rasterio
from rasterio.errors import RasterioIOError
from rasterio.transform import Affine

from src.data.geospatial_aligner import (
    GeospatialAlignmentError,
    TargetGridMetadata,
    align_rasters_to_grid,
)
from src.data.patch_extractor import extract_patches
from src.data.resolution_aligner import resize_raster_bands


class CloudMaskLoadError(RuntimeError):
    """Raised when a cloud-mask raster cannot be opened or read."""


def _mask_2d(mask: np.ndarray) -> np.ndarray:
    """Validate supported mask shape and return the underlying 2-D array."""
    if not isinstance(mask, np.ndarray):
        raise TypeError("mask must be a NumPy array")
    if mask.ndim == 3:
        if mask.shape[0] != 1:
            raise ValueError("3-D masks must have shape [1, height, width]")
        mask = mask[0]
    elif mask.ndim != 2:
        raise ValueError("mask must have [height, width] or [1, height, width] dimensions")
    if any(size <= 0 for size in mask.shape):
        raise ValueError("mask height and width must be greater than zero")
    if not (
        np.issubdtype(mask.dtype, np.number)
        or np.issubdtype(mask.dtype, np.bool_)
    ) or np.issubdtype(mask.dtype, np.complexfloating):
        raise TypeError("mask must contain real numeric or boolean values")
    return mask


def _validate_convention(cloudy_value: Real, clear_value: Real) -> tuple[Real, Real]:
    """Check that configured clear and cloudy labels are distinct real values."""
    for name, value in (("cloudy_value", cloudy_value), ("clear_value", clear_value)):
        if not isinstance(value, Real) or isinstance(value, (str, bytes, complex)):
            raise TypeError(f"{name} must be a real numeric value")
        if not np.isfinite(value):
            raise ValueError(f"{name} must be finite")
    if cloudy_value == clear_value:
        raise ValueError("cloudy_value and clear_value must be different")
    return cloudy_value, clear_value


def _validate_nodata_as(nodata_as: int | None) -> int | None:
    """Validate an optional explicit binary class for nodata pixels."""
    if nodata_as is None:
        return None
    if isinstance(nodata_as, (bool, np.bool_)):
        return int(nodata_as)
    if not isinstance(nodata_as, (int, np.integer)):
        raise TypeError("nodata_as must be 0, 1, or None")
    if nodata_as not in (0, 1):
        raise ValueError("nodata_as must be 0, 1, or None")
    return int(nodata_as)


def _map_nodata(
    values: np.ndarray,
    nodata: float | int | None,
    nodata_as: int | None,
    cloudy_value: Real,
    clear_value: Real,
) -> np.ndarray:
    """Replace metadata nodata only when the caller explicitly chooses a class."""
    if nodata is None:
        return values
    if np.isnan(nodata):
        nodata_pixels = np.isnan(values)
    else:
        nodata_pixels = values == nodata
    if np.any(nodata_pixels):
        if nodata_as is None:
            raise ValueError(
                "mask contains nodata pixels; pass nodata_as=0 (clear) or nodata_as=1 (cloudy) explicitly"
            )
        class_value = cloudy_value if nodata_as == 1 else clear_value
        values = values.astype(np.result_type(values.dtype, np.asarray(class_value).dtype), copy=True)
        values[nodata_pixels] = class_value
    return values


def convert_cloud_mask(
    mask: np.ndarray,
    *,
    cloudy_value: Real = 1,
    clear_value: Real = 0,
) -> np.ndarray:
    """Convert an explicitly encoded mask into a binary ``[height, width]`` array.

    The default input convention is exactly ``0 = clear`` and ``1 = cloudy``.
    Callers with a different encoding must pass both class values, for example
    ``cloudy_value=255, clear_value=0``. No other values are inferred as cloud,
    clear, or nodata: every pixel must exactly match one of the two configured
    class values. The result uses ``uint8`` with ``0 = clear`` and ``1 = cloudy``.

    Args:
        mask: NumPy mask shaped ``[height, width]`` or ``[1, height, width]``.
        cloudy_value: Exact source value that means cloudy. Defaults to 1.
        clear_value: Exact source value that means clear. Defaults to 0.

    Returns:
        A binary ``uint8`` array with shape ``[height, width]``.

    Raises:
        TypeError: If the array or class labels are not supported numeric types.
        ValueError: If the shape is unsupported, labels match, or pixels have
            values outside the configured two-class convention.
    """
    cloudy_value, clear_value = _validate_convention(cloudy_value, clear_value)
    values = _mask_2d(mask)
    valid = (values == cloudy_value) | (values == clear_value)
    if not np.all(valid):
        bad_values = np.unique(values[~valid])[:8].tolist()
        raise ValueError(
            "mask contains values outside the configured clear/cloud classes "
            f"({clear_value!r}, {cloudy_value!r}): {bad_values}"
        )
    return (values == cloudy_value).astype(np.uint8)


def load_cloud_mask(
    path: str | Path,
    *,
    cloudy_value: Real = 1,
    clear_value: Real = 0,
    nodata_as: int | None = None,
) -> np.ndarray:
    """Read and convert a single-band raster cloud mask to a binary 2-D array.

    The source raster must use the explicitly configured cloudy/clear values.
    If the file declares a nodata value and any pixels contain it, loading
    fails unless ``nodata_as`` is set to 0 (treat as clear) or 1 (treat as
    cloudy). The nodata mapping is intentionally explicit because a nodata
    pixel is not automatically a clear or cloudy observation.

    Args:
        path: Path to a readable single-band raster file.
        cloudy_value: Exact source value that means cloudy; defaults to 1.
        clear_value: Exact source value that means clear; defaults to 0.
        nodata_as: Optional binary class for pixels marked nodata in raster
            metadata. If omitted, encountering nodata pixels raises an error.

    Returns:
        A ``uint8`` mask shaped ``[height, width]`` containing only 0 and 1.

    Raises:
        FileNotFoundError: If the path does not exist.
        TypeError: If path or mask configuration has an invalid type.
        ValueError: If the raster is not single-band or has unconfigured
            values/nodata pixels.
        CloudMaskLoadError: If Rasterio cannot read the raster.
    """
    if not isinstance(path, (str, Path)):
        raise TypeError("path must be a string or pathlib.Path")
    cloudy_value, clear_value = _validate_convention(cloudy_value, clear_value)
    nodata_as = _validate_nodata_as(nodata_as)
    raster_path = Path(path)
    if not raster_path.exists():
        raise FileNotFoundError(f"Cloud-mask raster does not exist: {raster_path}")
    try:
        with rasterio.open(raster_path) as dataset:
            if dataset.count != 1:
                raise ValueError(f"cloud-mask raster must contain one band; found {dataset.count}")
            values = dataset.read(1)
            nodata = dataset.nodata
    except ValueError:
        raise
    except (RasterioIOError, OSError) as exc:
        raise CloudMaskLoadError(f"Could not read cloud-mask raster '{raster_path}': {exc}") from exc
    values = _map_nodata(values, nodata, nodata_as, cloudy_value, clear_value)
    return convert_cloud_mask(values, cloudy_value=cloudy_value, clear_value=clear_value)


def resize_cloud_mask(
    mask: np.ndarray,
    target_height: int,
    target_width: int,
    *,
    cloudy_value: Real = 1,
    clear_value: Real = 0,
) -> np.ndarray:
    """Resize a mask to target dimensions using nearest-neighbor only.

    Cloud masks are categorical: interpolation must not invent intermediate
    class labels. This function first converts the configured source classes
    to 0/1, then delegates to the project's array resizer with nearest-neighbor
    sampling. The returned mask is 2-D and remains binary.

    Args:
        mask: Mask shaped ``[height, width]`` or ``[1, height, width]``.
        target_height: Positive output height in pixels.
        target_width: Positive output width in pixels.
        cloudy_value: Exact source value that means cloudy; defaults to 1.
        clear_value: Exact source value that means clear; defaults to 0.

    Returns:
        A binary ``uint8`` mask with shape ``[target_height, target_width]``.

    Raises:
        TypeError: If the mask or target dimension types are invalid.
        ValueError: If dimensions, convention, or mask pixel values are invalid.
    """
    binary = convert_cloud_mask(mask, cloudy_value=cloudy_value, clear_value=clear_value)
    resized = resize_raster_bands(
        binary[np.newaxis, :, :],
        target_height=target_height,
        target_width=target_width,
        method="nearest",
    )
    return resized[0]


def align_cloud_mask(
    path: str | Path,
    *,
    reference: str | Path | None = None,
    target_crs: object | None = None,
    target_transform: Affine | None = None,
    target_width: int | None = None,
    target_height: int | None = None,
    cloudy_value: Real = 1,
    clear_value: Real = 0,
    nodata_as: int | None = None,
    src_nodata: Real | None = None,
) -> tuple[np.ndarray, TargetGridMetadata]:
    """Geospatially reproject a categorical mask onto a reference or explicit grid.

    This function delegates to :func:`align_rasters_to_grid`, which uses the
    mask raster's CRS and affine transform and calls Rasterio reprojection.
    Resampling is fixed to nearest-neighbor; bilinear interpolation is never
    used for categorical masks. Provide either a ``reference`` raster or the
    complete explicit target grid (CRS, transform, width, and height).

    Pixels marked nodata in the source, plus target cells outside the source
    coverage (represented internally as NaN), are rejected unless ``nodata_as``
    explicitly maps them to binary 0 (clear) or 1 (cloudy). Source class values
    must still follow the configured ``cloudy_value``/``clear_value`` pair.

    Args:
        path: Path to one single-band cloud-mask raster with a valid CRS.
        reference: Optional reference raster defining target CRS, transform,
            width, and height.
        target_crs: CRS for an explicit target grid.
        target_transform: Affine transform for an explicit target grid.
        target_width: Width in pixels for an explicit target grid.
        target_height: Height in pixels for an explicit target grid.
        cloudy_value: Exact input value meaning cloudy; defaults to 1.
        clear_value: Exact input value meaning clear; defaults to 0.
        nodata_as: Optional binary class for nodata or uncovered target cells.
        src_nodata: Optional source nodata override; when omitted, raster
            metadata is used.

    Returns:
        ``(mask, metadata)`` where mask is binary ``uint8`` shaped
        ``[target_height, target_width]`` and metadata describes the common
        target grid.

    Raises:
        FileNotFoundError: If the mask or reference raster does not exist.
        TypeError: If an argument has an unsupported type.
        ValueError: If geospatial metadata, target grid, mask classes, or
            nodata policy is invalid.
        GeospatialAlignmentError: If Rasterio cannot read or align a raster.
    """
    if not isinstance(path, (str, Path)):
        raise TypeError("path must be a string or pathlib.Path")
    cloudy_value, clear_value = _validate_convention(cloudy_value, clear_value)
    nodata_as = _validate_nodata_as(nodata_as)
    aligned, metadata = align_rasters_to_grid(
        [path],
        reference=reference,
        target_crs=target_crs,
        target_transform=target_transform,
        target_width=target_width,
        target_height=target_height,
        resampling="nearest",
        src_nodata=src_nodata,
        dst_nodata=np.nan,
    )
    values = aligned[0]
    nodata_pixels = ~np.isfinite(values)
    if np.any(nodata_pixels):
        if nodata_as is None:
            raise ValueError(
                "aligned mask contains nodata or uncovered cells; "
                "pass nodata_as=0 (clear) or nodata_as=1 (cloudy) explicitly"
            )
        values = values.copy()
        values[nodata_pixels] = cloudy_value if nodata_as == 1 else clear_value
    binary = convert_cloud_mask(values, cloudy_value=cloudy_value, clear_value=clear_value)
    return binary, metadata


def extract_mask_patches(
    mask: np.ndarray,
    patch_height: int,
    patch_width: int | None = None,
    stride: int | tuple[int, int] | None = None,
    *,
    cloudy_value: Real = 1,
    clear_value: Real = 0,
) -> np.ndarray:
    """Extract binary mask patches using the image patcher's exact grid rules.

    The existing :func:`extract_patches` function controls patch size, stride,
    row-major ordering, and bottom/right edge padding. The returned shape is
    ``[number_of_patches, 1, patch_height, patch_width]`` so mask patch index
    ``i`` aligns directly with image patch index ``i``.

    Args:
        mask: Mask shaped ``[height, width]`` or ``[1, height, width]``.
        patch_height: Positive patch height.
        patch_width: Positive patch width; defaults to square patches.
        stride: Positive shared stride or ``(vertical, horizontal)`` pair;
            defaults to non-overlapping patches.
        cloudy_value: Exact source value meaning cloudy; defaults to 1.
        clear_value: Exact source value meaning clear; defaults to 0.

    Returns:
        Binary mask patches shaped ``[N, 1, patch_height, patch_width]``.

    Raises:
        TypeError: If mask values or patch settings have invalid types.
        ValueError: If mask shape/classes or patch settings are invalid.
    """
    binary = convert_cloud_mask(mask, cloudy_value=cloudy_value, clear_value=clear_value)
    return extract_patches(binary[np.newaxis, :, :], patch_height, patch_width, stride)


def extract_aligned_image_mask_patches(
    image: np.ndarray,
    mask: np.ndarray,
    patch_height: int,
    patch_width: int | None = None,
    stride: int | tuple[int, int] | None = None,
    *,
    cloudy_value: Real = 1,
    clear_value: Real = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract image and mask patches on the exact same spatial patch grid.

    The image and mask must have identical height and width. Both are passed
    to the same patch extraction implementation with the same size and stride,
    which guarantees equal patch count, row-major ordering, and edge padding.
    The image output is ``[N, channels, patch_height, patch_width]``; the mask
    output is ``[N, 1, patch_height, patch_width]``.

    Args:
        image: Numeric image shaped ``[channels, height, width]``.
        mask: Cloud mask shaped ``[height, width]`` or ``[1, height, width]``.
        patch_height: Positive patch height.
        patch_width: Positive patch width; defaults to square patches.
        stride: Positive shared stride or ``(vertical, horizontal)`` pair;
            defaults to non-overlapping patches.
        cloudy_value: Exact source mask value meaning cloudy; defaults to 1.
        clear_value: Exact source mask value meaning clear; defaults to 0.

    Returns:
        A pair ``(image_patches, mask_patches)`` with matching patch indexes.

    Raises:
        TypeError: If image/mask array types or patch settings are invalid.
        ValueError: If image/mask dimensions or mask classes are incompatible.
    """
    binary = convert_cloud_mask(mask, cloudy_value=cloudy_value, clear_value=clear_value)
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a NumPy array")
    if image.ndim != 3:
        raise ValueError("image must have [channels, height, width] dimensions")
    if image.shape[1:] != binary.shape:
        raise ValueError(
            f"image and mask spatial dimensions must match; got {image.shape[1:]} and {binary.shape}"
        )
    image_patches = extract_patches(image, patch_height, patch_width, stride)
    mask_patches = extract_patches(binary[np.newaxis, :, :], patch_height, patch_width, stride)
    return image_patches, mask_patches
