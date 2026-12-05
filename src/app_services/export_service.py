"""Application wrapper for existing patch reconstruction and GeoTIFF output."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real
from pathlib import Path

import numpy as np

from src.inference.dsen2_cr_adapter import ReconstructedSample
from src.inference.output_reconstruction import (
    ReconstructedImage,
    convert_dsen2_cr_output,
    reconstruct_patches,
    write_reconstructed_geotiff,
)


@dataclass(frozen=True)
class ExportedReconstruction:
    """Reconstruction mosaic, explicitly scaled image, and destination path."""

    mosaic: ReconstructedImage
    image: np.ndarray
    path: Path


def export_reconstruction(
    sample: ReconstructedSample,
    output_path: str | Path,
    *,
    clipping: str = "none",
    dtype: str | np.dtype = "float32",
    nodata: Real | None = None,
) -> ExportedReconstruction:
    """Blend patches, explicitly convert model units, and write a GeoTIFF.

    ``clipping`` is forwarded unchanged to ``convert_dsen2_cr_output`` and
    must be ``none``, ``clip``, or ``raise``. The source grid comes from the
    preprocessing metadata carried by ``sample``.
    """
    mosaic = reconstruct_patches(sample)
    source_units = convert_dsen2_cr_output(mosaic.image, clipping=clipping)
    destination = write_reconstructed_geotiff(
        source_units,
        mosaic.metadata,
        output_path,
        band_descriptions=mosaic.band_names,
        dtype=dtype,
        nodata=nodata,
    )
    return ExportedReconstruction(mosaic=mosaic, image=source_units, path=destination)
