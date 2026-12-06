"""Input and raster metadata checks for the Streamlit application layer."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from collections.abc import Sequence

import numpy as np
import rasterio
from rasterio.transform import Affine

from src.preprocessing.dsen2_cr_input import DSEN2_CR_BAND_ORDER
from src.preprocessing.pipeline import PreprocessingConfig


@dataclass(frozen=True)
class RasterInspection:
    """Small metadata summary read without loading raster pixels."""

    path: str
    crs: str | None
    transform: Affine
    width: int
    height: int
    band_count: int
    dtypes: tuple[str, ...]
    nodata: tuple[float | int | None, ...]


def inspect_raster_metadata(path: str | Path) -> RasterInspection:
    """Read dimensions, band types, CRS, transform, and nodata from a raster.

    Pixel arrays are not loaded. Missing or unreadable files raise clear
    exceptions from the path check or Rasterio.
    """
    if not isinstance(path, (str, Path)):
        raise TypeError("path must be a string or pathlib.Path")
    raster_path = Path(path)
    if not raster_path.is_file():
        raise FileNotFoundError(f"Raster file does not exist: {raster_path}")
    try:
        with rasterio.open(raster_path) as dataset:
            return RasterInspection(
                path=str(raster_path),
                crs=None if dataset.crs is None else dataset.crs.to_string(),
                transform=dataset.transform,
                width=dataset.width,
                height=dataset.height,
                band_count=dataset.count,
                dtypes=tuple(dataset.dtypes),
                nodata=tuple(dataset.nodatavals),
            )
    except rasterio.errors.RasterioError as exc:
        raise ValueError(f"Could not read raster metadata from {raster_path}: {exc}") from exc


def validate_band_order(band_names: Sequence[str]) -> tuple[str, ...]:
    """Require the exact canonical DSen2-CR optical band sequence.

    The function never sorts or reorders caller input.
    """
    if isinstance(band_names, (str, bytes)) or not isinstance(band_names, Sequence):
        raise TypeError("band_names must be an ordered sequence of band labels")
    ordered_names = tuple(band_names)
    if ordered_names != DSEN2_CR_BAND_ORDER:
        raise ValueError(
            "DSen2-CR requires band_names in this exact order: "
            f"{DSEN2_CR_BAND_ORDER}; got {ordered_names}"
        )
    return ordered_names


def _validate_spatial_metadata(info: RasterInspection, role: str) -> None:
    """Reject rasters whose spatial grid cannot support reprojection."""
    if info.crs is None:
        raise ValueError(f"{role} has no CRS; provide authoritative geospatial metadata")
    if info.transform == Affine.identity() or not np.isfinite(tuple(info.transform)[:6]).all():
        raise ValueError(f"{role} has an invalid or identity affine transform")


def validate_preprocessing_inputs(config: PreprocessingConfig) -> tuple[RasterInspection, ...]:
    """Validate the exact raster inputs accepted by the current preprocessor.

    Requires 13 ordered, separate single-band rasters. A reference raster is
    optional: when absent, all input bands must already have exactly matching
    CRS, transform, width, and height, and that verified input grid is used.
    A cloud mask is optional and is never fabricated. If supplied, its grid is
    geospatially aligned by the core pipeline. Distinct optical source grids
    are allowed only when a reference grid is supplied.
    """
    if not isinstance(config, PreprocessingConfig):
        raise TypeError("config must be a PreprocessingConfig")
    if isinstance(config.band_paths, (str, bytes)) or not isinstance(config.band_paths, Sequence):
        raise TypeError("band_paths must be an ordered sequence of single-band raster paths")
    validate_band_order(config.band_names if config.band_names is not None else ())
    if len(config.band_paths) != len(DSEN2_CR_BAND_ORDER):
        raise ValueError(f"exactly {len(DSEN2_CR_BAND_ORDER)} separate band paths are required")

    bands = tuple(inspect_raster_metadata(path) for path in config.band_paths)
    for index, info in enumerate(bands):
        if info.band_count != 1:
            raise ValueError(
                f"band_paths[{index}] must be a single-band raster; got {info.band_count} bands. "
                "A multiband GeoTIFF adapter is not implemented."
            )
        _validate_spatial_metadata(info, f"band_paths[{index}]")

    extras: list[RasterInspection] = []
    if config.reference_raster is not None:
        reference = inspect_raster_metadata(config.reference_raster)
        _validate_spatial_metadata(reference, "reference_raster")
        extras.append(reference)
    else:
        first = bands[0]
        for index, info in enumerate(bands[1:], start=1):
            if (info.crs, info.transform, info.width, info.height) != (
                first.crs, first.transform, first.width, first.height
            ):
                raise ValueError(
                    "without a reference raster, all 13 bands must already share the same "
                    f"CRS, affine transform, width, and height; band_paths[{index}] differs"
                )
    if config.cloud_mask_path is not None:
        mask = inspect_raster_metadata(config.cloud_mask_path)
        if mask.band_count != 1:
            raise ValueError(f"cloud_mask_path must be a single-band raster; got {mask.band_count} bands")
        _validate_spatial_metadata(mask, "cloud_mask_path")
        extras.append(mask)
    if config.normalization_profile != "dsen2_cr":
        raise ValueError("application inference requires normalization_profile='dsen2_cr'")
    # The pipeline validates labels, nodata policy, patch settings, raster
    # compatibility, and pixel values when preprocess_sample is called.
    return bands + tuple(extras)
