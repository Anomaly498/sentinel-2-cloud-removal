"""Blend inferred patches, convert model units, and write geospatial outputs."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import Affine

from src.data.geospatial_aligner import TargetGridMetadata
from src.inference.dsen2_cr_adapter import ReconstructedSample
from src.preprocessing.pipeline import PreprocessingMetadata


@dataclass(frozen=True)
class ReconstructedImage:
    """A stitched channel-first image plus coverage and source-grid metadata.

    ``image`` is in the same normalized units as the model output until it is
    explicitly passed through :func:`convert_dsen2_cr_output`. ``coverage``
    marks pixels receiving at least one valid patch contribution, while
    ``contribution_counts`` records how many patches were averaged per pixel.
    """

    image: np.ndarray
    coverage: np.ndarray
    contribution_counts: np.ndarray
    metadata: PreprocessingMetadata
    band_names: tuple[str, ...]


class UncoveredPixelsError(ValueError):
    """Raised when patch positions leave one or more output pixels uncovered."""

    def __init__(self, coverage: np.ndarray):
        self.coverage = coverage
        self.uncovered_count = int((~coverage).sum())
        locations = np.argwhere(~coverage)
        preview = [tuple(int(value) for value in point) for point in locations[:10]]
        super().__init__(
            f"patches leave {self.uncovered_count} target pixel(s) uncovered; "
            f"first [row, column] locations: {preview}"
        )


def reconstruct_patches(sample: ReconstructedSample) -> ReconstructedImage:
    """Blend row-major inference patches into the original target dimensions.

    Overlaps use uniform averaging: every patch contributes equally to each
    covered pixel. Each patch is cropped to its recorded valid height/width,
    excluding bottom/right edge-padding pixels. A coverage count is built
    alongside the image; any missing target pixel raises
    :class:`UncoveredPixelsError` instead of receiving an invented value.

    Args:
        sample: Output of ``run_dsen2_cr_inference`` with its patch positions
            and preprocessing metadata intact.

    Returns:
        :class:`ReconstructedImage` containing a float32 ``[C,H,W]`` mosaic,
        a ``[H,W]`` coverage mask, per-pixel contribution counts, and the
        sample's target grid metadata and band order.
    """
    if not isinstance(sample, ReconstructedSample):
        raise TypeError("sample must be a ReconstructedSample")
    patches = sample.reconstructed_patches
    if not isinstance(patches, np.ndarray) or patches.ndim != 4:
        raise ValueError("reconstructed_patches must be a NumPy [N,C,patch_height,patch_width] array")
    if not np.issubdtype(patches.dtype, np.number) or np.issubdtype(patches.dtype, np.complexfloating):
        raise TypeError("reconstructed_patches must contain real numeric values")
    if not np.isfinite(patches).all():
        raise ValueError("reconstructed_patches contain NaN or infinite values")

    metadata = sample.metadata
    grid = metadata.target_grid
    expected_shape = (metadata.patch_count, len(sample.band_names), metadata.patch_height, metadata.patch_width)
    if patches.shape != expected_shape:
        raise ValueError(f"reconstructed_patches must have shape {expected_shape}; got {patches.shape}")
    if len(sample.patch_positions) != patches.shape[0]:
        raise ValueError("patch_positions count must equal reconstructed patch count")
    if len(sample.band_names) != grid.band_count:
        raise ValueError("band_names count must match the target-grid band count")
    if grid.width <= 0 or grid.height <= 0:
        raise ValueError("target grid dimensions must be positive")

    totals = np.zeros((len(sample.band_names), grid.height, grid.width), dtype=np.float64)
    counts = np.zeros((grid.height, grid.width), dtype=np.uint32)
    for expected_index, (patch, position) in enumerate(zip(patches, sample.patch_positions, strict=True)):
        if position.index != expected_index:
            raise ValueError("patch positions must retain the original sequential patch indices")
        values = (position.row_off, position.col_off, position.valid_height, position.valid_width)
        if any(not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_)) for value in values):
            raise TypeError("patch offsets and valid extents must be integers")
        row, column, valid_height, valid_width = (int(value) for value in values)
        if row < 0 or column < 0 or valid_height <= 0 or valid_width <= 0:
            raise ValueError(f"patch {expected_index} has invalid position or valid extent")
        if valid_height > patches.shape[2] or valid_width > patches.shape[3]:
            raise ValueError(f"patch {expected_index} valid extent exceeds its patch dimensions")
        if row + valid_height > grid.height or column + valid_width > grid.width:
            raise ValueError(f"patch {expected_index} valid extent exceeds the target grid")

        target_slice = (slice(row, row + valid_height), slice(column, column + valid_width))
        totals[(slice(None), *target_slice)] += patch[:, :valid_height, :valid_width]
        counts[target_slice] += 1

    coverage = counts > 0
    if not coverage.all():
        raise UncoveredPixelsError(coverage)
    image = (totals / counts[np.newaxis, :, :]).astype(np.float32)
    return ReconstructedImage(image, coverage, counts, metadata, tuple(sample.band_names))


def convert_dsen2_cr_output(
    normalized_image: np.ndarray,
    *,
    clipping: str = "none",
) -> np.ndarray:
    """Convert model outputs to source optical units using an explicit policy.

    The model's input transform was ``clip(source, 0, 10000) / 2000``; its
    inverse scale is therefore ``normalized * 2000``. Predictions are not
    clipped by default. Choose ``clipping="clip"`` to clamp to the original
    input bounds, or ``clipping="raise"`` to reject values outside those
    bounds. This policy is explicit because predictions may be negative or
    exceed 10000.

    Args:
        normalized_image: Real numeric NumPy array, conventionally ``[C,H,W]``.
        clipping: One of ``"none"``, ``"clip"``, or ``"raise"``.

    Returns:
        Float32 array in the corresponding unnormalized optical units.
    """
    if not isinstance(normalized_image, np.ndarray):
        raise TypeError("normalized_image must be a NumPy array")
    if normalized_image.ndim != 3 or any(size <= 0 for size in normalized_image.shape):
        raise ValueError("normalized_image must have non-empty [channels, height, width] dimensions")
    if not np.issubdtype(normalized_image.dtype, np.number) or np.issubdtype(
        normalized_image.dtype, np.complexfloating
    ):
        raise TypeError("normalized_image must contain real numeric values")
    if not np.isfinite(normalized_image).all():
        raise ValueError("normalized_image contains NaN or infinite values")
    if clipping not in {"none", "clip", "raise"}:
        raise ValueError("clipping must be 'none', 'clip', or 'raise'")

    output = normalized_image.astype(np.float32, copy=False) * np.float32(2000.0)
    if clipping == "clip":
        output = np.clip(output, 0.0, 10000.0)
    elif clipping == "raise" and (np.any(output < 0.0) or np.any(output > 10000.0)):
        raise ValueError("converted predictions fall outside [0, 10000] and clipping='raise'")
    if not np.isfinite(output).all():
        raise ValueError("scaled output overflowed float32; normalized values are too large")
    return np.ascontiguousarray(output, dtype=np.float32)


def write_reconstructed_geotiff(
    image: np.ndarray,
    metadata: PreprocessingMetadata,
    output_path: str | Path,
    *,
    band_descriptions: tuple[str, ...] | None = None,
    dtype: str | np.dtype = "float32",
    nodata: Real | None = None,
) -> Path:
    """Write a channel-first image with its recorded target-grid georeferencing.

    The raster CRS, affine transform, width, and height come only from the
    preprocessing target-grid metadata (normally the configured reference
    raster). The writer does not infer or invent geospatial information.
    Output values should already be converted to desired units. Float32 and
    no nodata marker are the defaults; other dtypes and a nodata value must
    be selected deliberately by the caller. Integer output types round values
    to the nearest integer before writing.

    Args:
        image: Real numeric ``[C,H,W]`` NumPy array matching metadata grid.
        metadata: Preprocessing metadata containing the target grid.
        output_path: Destination GeoTIFF path.
        band_descriptions: Ordered labels; defaults to metadata.band_names.
        dtype: Raster output dtype (defaults to ``"float32"``).
        nodata: Optional explicit nodata value. NaN is allowed only for
            floating output types.

    Returns:
        The destination path.
    """
    if not isinstance(image, np.ndarray) or image.ndim != 3:
        raise ValueError("image must be a NumPy [channels, height, width] array")
    if not np.issubdtype(image.dtype, np.number) or np.issubdtype(image.dtype, np.complexfloating):
        raise TypeError("image must contain real numeric values")
    if not np.isfinite(image).all():
        raise ValueError("image contains NaN or infinite values; configure nodata handling before writing")
    if not isinstance(metadata, PreprocessingMetadata):
        raise TypeError("metadata must be PreprocessingMetadata from preprocess_sample")
    grid: TargetGridMetadata = metadata.target_grid
    if grid.crs is None:
        raise ValueError("target grid metadata has no CRS; refusing to write ungeoreferenced output")
    if not isinstance(grid.transform, Affine) or grid.transform == Affine.identity():
        raise ValueError("target grid metadata must contain a valid non-identity affine transform")
    if not np.isfinite(tuple(grid.transform)[:6]).all():
        raise ValueError("target affine transform must contain finite coefficients")
    channels, height, width = image.shape
    if channels != 13:
        raise ValueError(f"DSen2-CR GeoTIFF output requires exactly 13 bands; got {channels}")
    if (height, width) != (grid.height, grid.width):
        raise ValueError(
            f"image dimensions {(height, width)} do not match target grid {(grid.height, grid.width)}"
        )
    if band_descriptions is None:
        descriptions = () if metadata.band_names is None else tuple(metadata.band_names)
    else:
        if isinstance(band_descriptions, (str, bytes)):
            raise TypeError("band_descriptions must be an ordered sequence of band labels")
        descriptions = tuple(band_descriptions)
    if len(descriptions) != channels or any(not isinstance(name, str) or not name for name in descriptions):
        raise ValueError("band_descriptions must provide one non-empty label per image channel")
    if channels != grid.band_count:
        raise ValueError(f"image has {channels} channels but target grid metadata records {grid.band_count}")
    if not isinstance(output_path, (str, Path)):
        raise TypeError("output_path must be a string or pathlib.Path")

    try:
        output_dtype = np.dtype(dtype)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"unsupported output dtype: {dtype!r}") from exc
    if not np.issubdtype(output_dtype, np.number) or np.issubdtype(output_dtype, np.complexfloating):
        raise TypeError("output dtype must be a real numeric dtype")
    if nodata is not None:
        if not isinstance(nodata, Real) or isinstance(nodata, (bool, np.bool_)):
            raise TypeError("nodata must be a real number or None")
        if np.isnan(nodata) and not np.issubdtype(output_dtype, np.floating):
            raise ValueError("NaN nodata requires a floating output dtype")
        if np.isinf(nodata):
            raise ValueError("infinite nodata values are unsupported")
        if np.isfinite(nodata):
            limits = (
                np.iinfo(output_dtype)
                if np.issubdtype(output_dtype, np.integer)
                else np.finfo(output_dtype)
            )
            if nodata < limits.min or nodata > limits.max:
                raise ValueError("nodata value cannot be represented by the selected output dtype")
            if np.any(image == nodata):
                raise ValueError("nodata value collides with a valid image pixel")

    destination = Path(output_path)
    limits = (
        np.iinfo(output_dtype)
        if np.issubdtype(output_dtype, np.integer)
        else np.finfo(output_dtype)
    )
    if np.any(image < limits.min) or np.any(image > limits.max):
        raise ValueError("image values cannot be represented by the selected output dtype")
    cast_image = (
        np.rint(image).astype(output_dtype)
        if np.issubdtype(output_dtype, np.integer)
        else image.astype(output_dtype)
    )
    profile = {
        "driver": "GTiff",
        "width": grid.width,
        "height": grid.height,
        "count": channels,
        "dtype": output_dtype.name,
        "crs": grid.crs,
        "transform": grid.transform,
    }
    if nodata is not None:
        profile["nodata"] = nodata
    with rasterio.open(destination, "w", **profile) as dataset:
        dataset.write(cast_image)
        for band_index, description in enumerate(descriptions, start=1):
            dataset.set_band_description(band_index, description)
    return destination


__all__ = [
    "ReconstructedImage",
    "UncoveredPixelsError",
    "convert_dsen2_cr_output",
    "reconstruct_patches",
    "write_reconstructed_geotiff",
]
