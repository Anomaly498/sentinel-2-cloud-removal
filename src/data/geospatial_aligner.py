"""Reproject single-band rasters onto a shared, explicitly defined grid."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import hypot
from numbers import Real
from pathlib import Path

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.errors import RasterioIOError
from rasterio.transform import Affine
from rasterio.warp import reproject


@dataclass(frozen=True)
class TargetGridMetadata:
    """Describe the common grid used for all aligned output bands."""

    crs: CRS
    transform: Affine
    width: int
    height: int
    resolution: tuple[float, float]
    band_count: int
    source_paths: tuple[str, ...]
    resampling: str
    destination_nodata: float


class GeospatialAlignmentError(RuntimeError):
    """Raised when a source or reference file cannot be read as a raster."""


def _validate_dimension(value: object, name: str) -> int:
    """Validate one positive integer target dimension."""
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    if value <= 0:
        raise ValueError(f"{name} must be greater than zero")
    return value


def _validate_transform(transform: object, name: str) -> Affine:
    """Require a finite, non-singular affine transform with a real grid."""
    if not isinstance(transform, Affine):
        raise TypeError(f"{name} must be a rasterio Affine transform")
    coefficients = (transform.a, transform.b, transform.c, transform.d, transform.e, transform.f)
    if not all(np.isfinite(value) for value in coefficients):
        raise ValueError(f"{name} must contain only finite values")
    if transform == Affine.identity():
        raise ValueError(f"{name} is an identity transform; provide valid geospatial pixel coordinates")
    if transform.a * transform.e - transform.b * transform.d == 0:
        raise ValueError(f"{name} is singular and cannot describe a raster grid")
    return transform


def _parse_resampling(method: str) -> tuple[str, Resampling]:
    """Map the public method name to Rasterio's resampling enum."""
    if not isinstance(method, str):
        raise TypeError("resampling must be 'nearest' or 'bilinear'")
    normalized = method.lower()
    choices = {"nearest": Resampling.nearest, "bilinear": Resampling.bilinear}
    if normalized not in choices:
        raise ValueError("resampling must be 'nearest' or 'bilinear'")
    return normalized, choices[normalized]


def _source_nodata_values(
    src_nodata: Real | Sequence[Real | None] | None,
    count: int,
) -> tuple[float | None, ...] | None:
    """Validate an optional shared or per-source nodata override."""
    if src_nodata is None:
        return None
    if isinstance(src_nodata, Real) and not isinstance(src_nodata, bool):
        values: tuple[Real | None, ...] = (src_nodata,) * count
    elif isinstance(src_nodata, Sequence) and not isinstance(src_nodata, (str, bytes)):
        if len(src_nodata) != count:
            raise ValueError(f"src_nodata must be a scalar or have one value for each of {count} input rasters")
        values = tuple(src_nodata)
    else:
        raise TypeError("src_nodata must be a number, a per-raster sequence, or None")

    normalized_values: list[float | None] = []
    for value in values:
        if value is None:
            normalized_values.append(None)
        elif not isinstance(value, Real) or isinstance(value, bool):
            raise TypeError("each src_nodata value must be numeric or None")
        elif np.isinf(value):
            raise ValueError("src_nodata values cannot be infinite")
        else:
            normalized_values.append(float(value))
    return tuple(normalized_values)


def _target_grid(
    reference: str | Path | None,
    target_crs: CRS | str | int | None,
    target_transform: Affine | None,
    target_width: int | None,
    target_height: int | None,
) -> tuple[CRS, Affine, int, int]:
    """Read a reference grid or validate a fully specified target grid."""
    explicit_values = (target_crs, target_transform, target_width, target_height)
    if reference is not None:
        if any(value is not None for value in explicit_values):
            raise ValueError("provide either reference or all explicit target grid values, not both")
        reference_path = Path(reference)
        if not reference_path.exists():
            raise FileNotFoundError(f"Reference raster does not exist: {reference_path}")
        try:
            with rasterio.open(reference_path) as dataset:
                if dataset.crs is None:
                    raise ValueError(f"Reference raster has no CRS: {reference_path}")
                return (
                    dataset.crs,
                    _validate_transform(dataset.transform, "reference transform"),
                    _validate_dimension(dataset.width, "reference width"),
                    _validate_dimension(dataset.height, "reference height"),
                )
        except ValueError:
            raise
        except (RasterioIOError, OSError) as exc:
            raise GeospatialAlignmentError(
                f"Could not read reference raster '{reference_path}': {exc}"
            ) from exc

    if any(value is None for value in explicit_values):
        raise ValueError(
            "without a reference raster, target_crs, target_transform, "
            "target_width, and target_height are all required"
        )
    try:
        crs = CRS.from_user_input(target_crs)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid target CRS: {target_crs!r}") from exc
    if crs is None:
        raise ValueError("target_crs cannot be empty")
    transform = _validate_transform(target_transform, "target_transform")
    width = _validate_dimension(target_width, "target_width")
    height = _validate_dimension(target_height, "target_height")
    return crs, transform, width, height


def align_rasters_to_grid(
    inputs: Sequence[str | Path],
    *,
    reference: str | Path | None = None,
    target_crs: CRS | str | int | None = None,
    target_transform: Affine | None = None,
    target_width: int | None = None,
    target_height: int | None = None,
    resampling: str = "bilinear",
    src_nodata: Real | Sequence[Real | None] | None = None,
    dst_nodata: Real = np.nan,
) -> tuple[np.ndarray, TargetGridMetadata]:
    """Reproject ordered single-band raster files to one common target grid.

    Supply either ``reference`` or all four explicit target grid arguments.
    Each item in ``inputs`` must be a path to a georeferenced single-band
    raster. The input list order is preserved as the output channel order.
    This explicit contract avoids guessing band selection or target
    resolution.

    ``src_nodata`` controls how source nodata is interpreted. If omitted,
    each raster's stored nodata value is used; if that raster has no nodata
    metadata, all its pixels are treated as valid. A scalar override applies
    to every source, or a sequence can provide one override per input (use
    ``None`` in the sequence to fall back to that source's metadata). The
    destination is initialized to ``dst_nodata`` (default NaN), so uncovered
    target pixels have an explicit fill value. The returned array uses a
    floating-point dtype so NaN nodata and bilinear interpolation are
    supported consistently.

    Nearest-neighbor resampling is useful for categorical data and exact
    sample selection. Bilinear resampling interpolates continuous image bands.
    Both operations use each file's CRS and affine transform through
    :func:`rasterio.warp.reproject`.

    Args:
        inputs: Ordered sequence of paths to single-band rasters.
        reference: Optional raster whose CRS, transform, width, and height
            define the target grid.
        target_crs: Target CRS for an explicitly configured grid.
        target_transform: Target affine transform for an explicit grid.
        target_width: Target width in pixels for an explicit grid.
        target_height: Target height in pixels for an explicit grid.
        resampling: ``"nearest"`` or ``"bilinear"``; defaults to bilinear.
        src_nodata: Source nodata override, per the behavior described above.
        dst_nodata: Value for target cells with no valid source sample. Must
            be numeric; defaults to NaN.

    Returns:
        ``(image, metadata)`` where image has shape
        ``[len(inputs), target_height, target_width]`` and metadata describes
        the common target CRS, transform, dimensions, resolution, band order,
        resampling method, and destination nodata value.

    Raises:
        FileNotFoundError: If an input or reference path does not exist.
        TypeError: If inputs, target dimensions, or nodata values have
            unsupported types.
        ValueError: If CRS/transform metadata, input band counts, target grid
            configuration, or method is invalid.
        GeospatialAlignmentError: If an existing raster cannot be read.
    """
    if isinstance(inputs, (str, bytes)) or not isinstance(inputs, Sequence):
        raise TypeError("inputs must be an ordered sequence of raster paths")
    if not inputs:
        raise ValueError("inputs must contain at least one raster path")
    if any(not isinstance(path, (str, Path)) for path in inputs):
        raise TypeError("each input must be a string or pathlib.Path")
    input_paths = tuple(Path(path) for path in inputs)
    missing = [path for path in input_paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Input raster does not exist: {missing[0]}")

    method_name, resampling_method = _parse_resampling(resampling)
    source_nodata_overrides = _source_nodata_values(src_nodata, len(input_paths))
    if not isinstance(dst_nodata, Real) or isinstance(dst_nodata, bool):
        raise TypeError("dst_nodata must be a numeric value")
    if np.isinf(dst_nodata):
        raise ValueError("dst_nodata cannot be infinite")
    destination_nodata = float(dst_nodata)
    grid_crs, grid_transform, grid_width, grid_height = _target_grid(
        reference, target_crs, target_transform, target_width, target_height
    )

    # Read and validate source rasters before allocating the output. Each
    # source is explicitly a single band so sequence position maps to channel.
    sources: list[tuple[np.ndarray, CRS, Affine, float | None, np.dtype]] = []
    for index, path in enumerate(input_paths):
        try:
            with rasterio.open(path) as dataset:
                if dataset.count != 1:
                    raise ValueError(
                        f"Input raster '{path}' has {dataset.count} bands; each input must be single-band"
                    )
                if dataset.crs is None:
                    raise ValueError(f"Input raster has no CRS: {path}")
                source_transform = _validate_transform(dataset.transform, f"source transform for '{path}'")
                if dataset.width <= 0 or dataset.height <= 0:
                    raise ValueError(f"Input raster has invalid dimensions: {path}")
                source_nodata = (
                    source_nodata_overrides[index]
                    if source_nodata_overrides is not None and source_nodata_overrides[index] is not None
                    else dataset.nodata
                )
                source_array = dataset.read(1)
                if not np.issubdtype(source_array.dtype, np.number) or np.issubdtype(
                    source_array.dtype, np.complexfloating
                ):
                    raise ValueError(f"Input raster has an unsupported data type: {path}")
                sources.append(
                    (source_array, dataset.crs, source_transform, source_nodata, source_array.dtype)
                )
        except ValueError:
            raise
        except (RasterioIOError, OSError) as exc:
            raise GeospatialAlignmentError(f"Could not read input raster '{path}': {exc}") from exc

    output_dtype = np.dtype(np.result_type(*(source[4] for source in sources), np.float32))
    aligned = np.empty((len(sources), grid_height, grid_width), dtype=output_dtype)
    for channel, (source_array, source_crs, source_transform, source_nodata, _) in enumerate(sources):
        destination = np.full((grid_height, grid_width), destination_nodata, dtype=output_dtype)
        reproject(
            source=source_array,
            destination=destination,
            src_transform=source_transform,
            src_crs=source_crs,
            src_nodata=source_nodata,
            dst_transform=grid_transform,
            dst_crs=grid_crs,
            dst_nodata=destination_nodata,
            resampling=resampling_method,
            init_dest_nodata=True,
        )
        aligned[channel] = destination

    resolution = (
        hypot(grid_transform.a, grid_transform.d),
        hypot(grid_transform.b, grid_transform.e),
    )
    metadata = TargetGridMetadata(
        crs=grid_crs,
        transform=grid_transform,
        width=grid_width,
        height=grid_height,
        resolution=resolution,
        band_count=len(sources),
        source_paths=tuple(str(path) for path in input_paths),
        resampling=method_name,
        destination_nodata=destination_nodata,
    )
    return aligned, metadata
