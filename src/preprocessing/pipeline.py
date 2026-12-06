"""Single-sample preprocessing orchestration for ordered image bands and optional masks."""

from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral, Real
from pathlib import Path
from typing import Literal

import numpy as np
from rasterio.transform import Affine

from src.data.cloud_mask import align_cloud_mask, convert_cloud_mask, extract_aligned_image_mask_patches
from src.data.geospatial_aligner import TargetGridMetadata, align_rasters_to_grid
from src.data.normalization import normalize_image
from src.data.patch_extractor import extract_patches
from src.preprocessing.dsen2_cr_input import (
    DSEN2_CR_BAND_ORDER,
    DSEN2_CR_CHANNEL_COUNT,
    preprocess_dsen2_cr_optical,
)


BandBound = float | Sequence[float] | np.ndarray
ImageNodata = Real | Sequence[Real | None] | None


@dataclass(frozen=True)
class PreprocessingConfig:
    """Explicit inputs and processing choices for one optical image sample.

    ``band_paths`` is ordered: its exact order becomes the image channel
    order. This is the current band-input boundary. A future raster adapter
    can supply an equivalent ordered band representation without changing
    normalization, mask pairing, or patch extraction.

    ``cloud_mask_nodata_as`` is deliberately required when a mask is supplied.
    Set it to ``None`` to
    reject source nodata and uncovered mask pixels, or to 0/1 to explicitly
    classify them as clear/cloudy. Image nodata and uncovered cells remain
    NaN through alignment and are rejected by the pipeline; no replacement
    value is guessed.
    """

    band_paths: Sequence[str | Path]
    reference_raster: str | Path | None
    cloud_mask_path: str | Path | None
    data_min: BandBound | None
    data_max: BandBound | None
    patch_height: int
    cloudy_value: Real
    clear_value: Real
    cloud_mask_nodata_as: int | None
    patch_width: int | None = None
    stride: int | tuple[int, int] | None = None
    output_min: BandBound = 0.0
    output_max: BandBound = 1.0
    image_resampling: str = "bilinear"
    image_src_nodata: ImageNodata = None
    cloud_mask_src_nodata: Real | None = None
    normalization_profile: Literal["generic_minmax", "dsen2_cr"] = "generic_minmax"
    band_names: Sequence[str] | None = None


@dataclass(frozen=True)
class PreprocessingMetadata:
    """Record the effective configuration and target grid for a sample."""

    target_grid: TargetGridMetadata
    band_paths: tuple[str, ...]
    cloud_mask_path: str | None
    image_resampling: str
    data_min: float | tuple[float, ...]
    data_max: float | tuple[float, ...]
    output_min: float | tuple[float, ...]
    output_max: float | tuple[float, ...]
    cloudy_value: float
    clear_value: float
    cloud_mask_nodata_as: int | None
    image_nodata_policy: str
    cloud_mask_src_nodata: float | None
    patch_height: int
    patch_width: int
    stride: tuple[int, int]
    patch_count: int
    normalization_profile: str
    band_names: tuple[str, ...] | None


@dataclass(frozen=True)
class PreprocessedSample:
    """Hold image patches, optional synchronized mask patches, and metadata."""

    image_patches: np.ndarray
    mask_patches: np.ndarray | None
    metadata: PreprocessingMetadata


def _require_file(value: object, name: str) -> Path:
    """Validate one configured raster path and ensure it points to a file."""
    if not isinstance(value, (str, Path)):
        raise TypeError(f"{name} must be a string or pathlib.Path")
    path = Path(value)
    if not path.exists():
        raise FileNotFoundError(f"{name} does not exist: {path}")
    if not path.is_file():
        raise ValueError(f"{name} is not a file: {path}")
    return path


def _validate_band_paths(value: object) -> tuple[Path, ...]:
    """Return an ordered tuple of validated single-band source paths."""
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError("band_paths must be an ordered sequence of raster paths")
    if not value:
        raise ValueError("band_paths must contain at least one raster path")
    paths = tuple(_require_file(path, f"band_paths[{index}]") for index, path in enumerate(value))
    return paths


def _positive_integer(value: object, name: str) -> int:
    """Validate a positive integer preprocessing setting."""
    if not isinstance(value, Integral) or isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer")
    if value <= 0:
        raise ValueError(f"{name} must be greater than zero")
    return int(value)


def _validate_patch_settings(
    patch_height: object,
    patch_width: object,
    stride: object,
) -> tuple[int, int, tuple[int, int]]:
    """Validate patch geometry before opening or aligning raster data."""
    height = _positive_integer(patch_height, "patch_height")
    width = height if patch_width is None else _positive_integer(patch_width, "patch_width")
    if stride is None:
        stride_height, stride_width = height, width
    elif isinstance(stride, Integral) and not isinstance(stride, (bool, np.bool_)):
        stride_height = stride_width = _positive_integer(stride, "stride")
    elif isinstance(stride, (tuple, list)) and len(stride) == 2:
        stride_height = _positive_integer(stride[0], "stride height")
        stride_width = _positive_integer(stride[1], "stride width")
    else:
        raise TypeError("stride must be a positive integer, a (height, width) pair, or None")
    if stride_height > height or stride_width > width:
        raise ValueError("stride cannot exceed the matching patch dimension; that would leave gaps")
    return height, width, (stride_height, stride_width)


def _validate_nodata_configuration(
    image_src_nodata: ImageNodata,
    mask_src_nodata: Real | None,
    band_count: int,
) -> None:
    """Validate nodata overrides without changing their values or meaning."""
    if image_src_nodata is not None:
        if isinstance(image_src_nodata, Real) and not isinstance(image_src_nodata, bool):
            nodata_values: tuple[Real | None, ...] = (image_src_nodata,) * band_count
        elif isinstance(image_src_nodata, Sequence) and not isinstance(image_src_nodata, (str, bytes)):
            if len(image_src_nodata) != band_count:
                raise ValueError("image_src_nodata must have one value per band")
            nodata_values = tuple(image_src_nodata)
        else:
            raise TypeError("image_src_nodata must be numeric, a per-band sequence, or None")
        for value in nodata_values:
            if value is not None and (not isinstance(value, Real) or isinstance(value, bool) or np.isinf(value)):
                raise ValueError("each image_src_nodata value must be numeric, finite or NaN, or None")
    if mask_src_nodata is not None:
        if not isinstance(mask_src_nodata, Real) or isinstance(mask_src_nodata, bool):
            raise TypeError("cloud_mask_src_nodata must be numeric or None")
        if np.isinf(mask_src_nodata):
            raise ValueError("cloud_mask_src_nodata cannot be infinite")


def _snapshot_bound(value: BandBound, band_count: int) -> float | tuple[float, ...]:
    """Store a validated scalar or per-band bound as immutable metadata."""
    values = np.asarray(value)
    if values.ndim == 0:
        return float(values.item())
    if values.ndim == 1 and values.size == band_count:
        return tuple(float(item) for item in values)
    raise ValueError("normalization bounds must be scalar or have one value per image band")


def _target_grids_match(image_grid: TargetGridMetadata, mask_grid: TargetGridMetadata) -> bool:
    """Compare only target-grid identity, excluding source-specific metadata."""
    return (
        image_grid.crs == mask_grid.crs
        and image_grid.transform == mask_grid.transform
        and image_grid.width == mask_grid.width
        and image_grid.height == mask_grid.height
        and image_grid.resolution == mask_grid.resolution
    )


def _same_source_grid(left: Path, right: Path) -> bool:
    """Return whether two rasters have identical geospatial grids."""
    import rasterio

    with rasterio.open(left) as a, rasterio.open(right) as b:
        return (
            a.crs is not None and a.crs == b.crs
            and a.transform == b.transform
            and a.width == b.width and a.height == b.height
        )


def _align_ordered_band_paths(
    band_paths: tuple[Path, ...],
    reference: Path,
    *,
    resampling: str,
    src_nodata: ImageNodata,
) -> tuple[np.ndarray, TargetGridMetadata]:
    """Align the current ordered-path input representation as image channels.

    This small seam keeps file-list handling separate from the rest of the
    orchestration. A later adapter can produce the same ordered aligned array
    and target-grid metadata while leaving normalization and patch pairing
    unchanged.
    """
    return align_rasters_to_grid(
        band_paths,
        reference=reference,
        resampling=resampling,
        src_nodata=src_nodata,
        dst_nodata=np.nan,
    )


def preprocess_sample(config: PreprocessingConfig) -> PreprocessedSample:
    """Align and patch one image plus an optional cloud mask.

    Processing order is: validate configuration and file paths; geospatially
    align ordered single-band image files to a reference raster, or to the
    first band when all bands already have the exact same verified grid; align
    an optional cloud-mask file to that grid; reject non-finite image values;
    normalize; then extract image patches and, when supplied, synchronized
    mask patches. No reference grid or mask is fabricated.

    The default ``generic_minmax`` profile uses the configurable generic
    normalizer. Select ``normalization_profile="dsen2_cr"`` to apply the
    pretrained checkpoint's exact clip-then-divide transformation. That mode
    requires exactly 13 ordered ``band_names`` matching
    :data:`DSEN2_CR_BAND_ORDER`; its generic ``data_min``, ``data_max``,
    ``output_min``, and ``output_max`` settings are ignored.

    Image source nodata defaults to the raster metadata via the geospatial
    aligner. Its destination nodata is always NaN, and this function rejects
    those cells rather than guessing a fill value. Cloud-mask nodata is
    rejected unless ``cloud_mask_nodata_as`` explicitly maps it to clear (0)
    or cloudy (1).

    Args:
        config: Immutable-by-convention settings for exactly one sample. The
            order of ``band_paths`` defines every image channel and must match
            the order of all per-band normalization bounds.

    Returns:
        A :class:`PreprocessedSample` containing image patches as a floating
        NumPy array ``[N, C, patch_height, patch_width]``, optional mask
        patches as a ``uint8`` array ``[N, 1, patch_height, patch_width]``
        with canonical 0/1 labels (or ``None``), and metadata describing the
        verified target grid and processing configuration.

    Raises:
        FileNotFoundError: If an image band or supplied reference/mask is missing.
        TypeError: If configuration fields have unsupported types.
        ValueError: If configuration, raster metadata, mask labels, target
            grids, normalization bounds, or finite-value checks fail.
        GeospatialAlignmentError: If a raster cannot be read for alignment.
    """
    if not isinstance(config, PreprocessingConfig):
        raise TypeError("config must be a PreprocessingConfig")

    # Validate every local choice and path before performing raster I/O.
    band_paths = _validate_band_paths(config.band_paths)
    reference = (
        _require_file(config.reference_raster, "reference_raster")
        if config.reference_raster is not None else band_paths[0]
    )
    cloud_mask_path = (
        _require_file(config.cloud_mask_path, "cloud_mask_path")
        if config.cloud_mask_path is not None else None
    )
    if config.reference_raster is None:
        for index, path in enumerate(band_paths[1:], start=1):
            if not _same_source_grid(band_paths[0], path):
                raise ValueError(
                    "reference_raster is optional only when all 13 optical inputs already "
                    f"share an identical CRS, affine transform, width, and height; band_paths[{index}] differs"
                )
    patch_height, patch_width, stride = _validate_patch_settings(
        config.patch_height, config.patch_width, config.stride
    )
    if not isinstance(config.image_resampling, str) or config.image_resampling.lower() not in {
        "nearest", "bilinear"
    }:
        raise ValueError("image_resampling must be 'nearest' or 'bilinear'")
    image_resampling = config.image_resampling.lower()
    if config.cloud_mask_nodata_as is not None:
        if isinstance(config.cloud_mask_nodata_as, (bool, np.bool_)):
            mask_nodata_as = int(config.cloud_mask_nodata_as)
        elif isinstance(config.cloud_mask_nodata_as, Integral) and config.cloud_mask_nodata_as in (0, 1):
            mask_nodata_as = int(config.cloud_mask_nodata_as)
        else:
            raise ValueError("cloud_mask_nodata_as must be 0, 1, or None")
    else:
        mask_nodata_as = None

    if config.normalization_profile not in {"generic_minmax", "dsen2_cr"}:
        raise ValueError("normalization_profile must be 'generic_minmax' or 'dsen2_cr'")
    configured_band_names: tuple[str, ...] | None = None
    if config.band_names is not None:
        if isinstance(config.band_names, (str, bytes)) or not isinstance(config.band_names, Sequence):
            raise TypeError("band_names must be an ordered sequence of channel labels")
        if any(not isinstance(name, str) for name in config.band_names):
            raise TypeError("each band name must be a string")
        configured_band_names = tuple(config.band_names)
        if len(configured_band_names) != len(band_paths):
            raise ValueError("band_names must contain exactly one label for each band path")
    if config.normalization_profile == "dsen2_cr":
        if len(band_paths) != DSEN2_CR_CHANNEL_COUNT:
            raise ValueError(
                f"the dsen2_cr profile requires exactly {DSEN2_CR_CHANNEL_COUNT} band paths; "
                f"got {len(band_paths)}"
            )
        if configured_band_names != DSEN2_CR_BAND_ORDER:
            raise ValueError(
                "the dsen2_cr profile requires band_names in this exact order: "
                f"{DSEN2_CR_BAND_ORDER}"
            )
    else:
        # Reuse the generic normalizer's parameter validation. DSen2-CR mode
        # deliberately bypasses min-max normalization and performs clipping.
        normalize_image(
            np.zeros((len(band_paths), 1, 1), dtype=np.float32),
            config.data_min,
            config.data_max,
            config.output_min,
            config.output_max,
        )
    convert_cloud_mask(
        np.array([[config.clear_value, config.cloudy_value]]),
        cloudy_value=config.cloudy_value,
        clear_value=config.clear_value,
    )
    _validate_nodata_configuration(config.image_src_nodata, config.cloud_mask_src_nodata, len(band_paths))

    aligned_image, image_grid = _align_ordered_band_paths(
        band_paths,
        reference,
        resampling=image_resampling,
        src_nodata=config.image_src_nodata,
    )
    aligned_mask = None
    if cloud_mask_path is not None:
        aligned_mask, mask_grid = align_cloud_mask(
            cloud_mask_path,
            reference=reference,
            cloudy_value=config.cloudy_value,
            clear_value=config.clear_value,
            nodata_as=mask_nodata_as,
            src_nodata=config.cloud_mask_src_nodata,
        )
        if not _target_grids_match(image_grid, mask_grid):
            raise ValueError("aligned image and cloud mask target-grid metadata do not match")
    expected_image_shape = (len(band_paths), image_grid.height, image_grid.width)
    if aligned_image.shape != expected_image_shape:
        raise ValueError(f"aligned image shape must be {expected_image_shape}, got {aligned_image.shape}")
    if aligned_mask is not None and aligned_mask.shape != (image_grid.height, image_grid.width):
        raise ValueError(
            "aligned cloud mask dimensions do not match the image target grid: "
            f"expected {(image_grid.height, image_grid.width)}, got {aligned_mask.shape}"
        )

    finite_image = np.isfinite(aligned_image)
    if not finite_image.all():
        first_bad = np.unravel_index(np.argmax(~finite_image), finite_image.shape)
        bad_count = int((~finite_image).sum())
        raise ValueError(
            f"aligned image contains {bad_count} non-finite value(s); first at "
            f"[channel, row, column]={first_bad}. Resolve source nodata or target coverage explicitly."
        )

    if config.normalization_profile == "dsen2_cr":
        normalized_image = preprocess_dsen2_cr_optical(
            aligned_image,
            channel_axis=0,
            band_names=configured_band_names,
        )
    else:
        normalized_image = normalize_image(
            aligned_image,
            config.data_min,
            config.data_max,
            config.output_min,
            config.output_max,
        )
    if not np.isfinite(normalized_image).all():
        raise ValueError("normalized image contains non-finite values; check image data and normalization bounds")

    if aligned_mask is None:
        image_patches = extract_patches(normalized_image, patch_height, patch_width, stride)
        mask_patches = None
    else:
        image_patches, mask_patches = extract_aligned_image_mask_patches(
            normalized_image,
            aligned_mask,
            patch_height=patch_height,
            patch_width=patch_width,
            stride=stride,
        )
    metadata = PreprocessingMetadata(
        target_grid=image_grid,
        band_paths=tuple(str(path) for path in band_paths),
        cloud_mask_path=None if cloud_mask_path is None else str(cloud_mask_path),
        image_resampling=image_resampling,
        data_min=(
            0.0 if config.normalization_profile == "dsen2_cr"
            else _snapshot_bound(config.data_min, len(band_paths))
        ),
        data_max=(
            10000.0 if config.normalization_profile == "dsen2_cr"
            else _snapshot_bound(config.data_max, len(band_paths))
        ),
        output_min=(
            0.0 if config.normalization_profile == "dsen2_cr"
            else _snapshot_bound(config.output_min, len(band_paths))
        ),
        output_max=(
            5.0 if config.normalization_profile == "dsen2_cr"
            else _snapshot_bound(config.output_max, len(band_paths))
        ),
        cloudy_value=float(config.cloudy_value),
        clear_value=float(config.clear_value),
        cloud_mask_nodata_as=mask_nodata_as,
        image_nodata_policy="reject non-finite aligned values; no replacement",
        cloud_mask_src_nodata=(
            None if config.cloud_mask_src_nodata is None else float(config.cloud_mask_src_nodata)
        ),
        patch_height=patch_height,
        patch_width=patch_width,
        stride=stride,
        patch_count=image_patches.shape[0],
        normalization_profile=config.normalization_profile,
        band_names=configured_band_names,
    )
    return PreprocessedSample(image_patches, mask_patches, metadata)
