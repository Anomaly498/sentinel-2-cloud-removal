"""Read multi-band raster images without altering their native grid."""

from dataclasses import dataclass
from math import hypot
from pathlib import Path
from typing import Sequence

import numpy as np
import rasterio
from rasterio.errors import RasterioIOError
from rasterio.transform import Affine


@dataclass(frozen=True)
class RasterMetadata:
    """Spatial and band information describing a loaded raster.

    ``resolution`` is the pixel size in the coordinate units of ``crs``.
    The dimensions describe the native raster grid; this loader never resizes
    bands. Standard raster files expose one shared grid for all their bands.
    """

    crs: object | None
    transform: Affine
    width: int
    height: int
    band_count: int
    resolution: tuple[float, float]
    selected_bands: tuple[int, ...]
    band_dimensions: tuple[tuple[int, int], ...]


class RasterLoadError(RuntimeError):
    """Raised when an existing file cannot be read as a raster image."""


def load_raster_image(
    path: str | Path,
    bands: Sequence[int] | None = None,
) -> tuple[np.ndarray, RasterMetadata]:
    """Load a raster into a NumPy ``[channels, height, width]`` array.

    Args:
        path: Path to a raster supported by Rasterio, such as a GeoTIFF.
        bands: Optional sequence of 1-based band indexes. When omitted, every
            band is read in its original file order. When provided, bands are
            returned in the requested order. This lets callers configure band
            selection without fixing a Sentinel-2-specific selection here.

    Returns:
        A pair ``(image, metadata)``. ``image`` keeps the source data type
        and has shape ``[selected_channels, height, width]``. ``metadata``
        contains the source CRS, affine transform, native width and height,
        total source band count, pixel resolution, selected indexes, and the
        dimensions associated with each selected band.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        TypeError: If ``path`` or the band selection has an unsupported type.
        ValueError: If the band selection is empty, has invalid indexes, or
            contains duplicate indexes.
        RasterLoadError: If the existing file cannot be opened or read as a
            raster.
    """
    if not isinstance(path, (str, Path)):
        raise TypeError("path must be a string or pathlib.Path")
    raster_path = Path(path)
    if not raster_path.exists():
        raise FileNotFoundError(f"Raster file does not exist: {raster_path}")

    requested_bands: tuple[int, ...] | None
    if bands is None:
        requested_bands = None
    else:
        if isinstance(bands, (str, bytes)) or not isinstance(bands, Sequence):
            raise TypeError("bands must be a sequence of 1-based integer indexes or None")
        if not bands:
            raise ValueError("bands cannot be empty; use None to read all bands")
        if any(not isinstance(index, int) or isinstance(index, bool) for index in bands):
            raise TypeError("each band index must be an integer")
        requested_bands = tuple(bands)
        if len(set(requested_bands)) != len(requested_bands):
            raise ValueError("band indexes must not contain duplicates")

    try:
        with rasterio.open(raster_path) as dataset:
            if dataset.count < 1:
                raise RasterLoadError(f"Raster has no bands: {raster_path}")
            indexes = requested_bands or tuple(range(1, dataset.count + 1))
            invalid = [index for index in indexes if index < 1 or index > dataset.count]
            if invalid:
                raise ValueError(
                    f"Invalid band index {invalid[0]}; raster has bands 1 through {dataset.count}"
                )

            image = dataset.read(indexes)
            transform = dataset.transform
            # Use vector lengths so the reported pixel size also accounts for
            # rotated affine grids, not just north-up rasters.
            resolution = (
                hypot(transform.a, transform.d),
                hypot(transform.b, transform.e),
            )
            metadata = RasterMetadata(
                crs=dataset.crs,
                transform=transform,
                width=dataset.width,
                height=dataset.height,
                band_count=dataset.count,
                resolution=resolution,
                selected_bands=tuple(indexes),
                band_dimensions=tuple((dataset.width, dataset.height) for _ in indexes),
            )
    except ValueError:
        # Keep our clear band-selection errors distinct from file-read errors.
        raise
    except (RasterioIOError, OSError) as exc:
        raise RasterLoadError(f"Could not read raster file '{raster_path}': {exc}") from exc

    return image, metadata
