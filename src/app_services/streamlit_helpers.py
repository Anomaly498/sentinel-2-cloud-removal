"""Pure helper functions for the Streamlit Sentinel-2 Cloud Removal dashboard."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import transform_bounds

from src.evaluation.metrics import calculate_all_metrics
from src.preprocessing.dsen2_cr_input import DSEN2_CR_BAND_ORDER

BAND_LABEL_PATTERN = re.compile(r"(?:^|[^A-Z0-9])(B(?:0[1-9]|1[0-2]|8A))(?![A-Z0-9])")

DISPLAY_PRESETS: dict[str, tuple[str, str, str]] = {
    "Natural Color (B04 / B03 / B02)": ("B04", "B03", "B02"),
    "False Color NIR (B08 / B04 / B03)": ("B08", "B04", "B03"),
    "False Color SWIR (B12 / B8A / B04)": ("B12", "B8A", "B04"),
}


def extract_band_label(filename: str) -> str | None:
    """Extract a canonical Sentinel-2 band identifier from a filename, if present."""
    stem = Path(filename).stem.upper()
    match = BAND_LABEL_PATTERN.search(stem)
    if not match:
        return None
    label = match.group(1)
    return label if label in DSEN2_CR_BAND_ORDER else None


def map_files_to_band_slots(filenames: Sequence[str]) -> tuple[dict[str, str], list[str], list[str]]:
    """Map uploaded filenames to canonical band slots without guessing unlabeled files.

    Returns ``(slot_map, missing_bands, unmatched_files)``. Duplicate band labels
    keep the first file and record subsequent collisions in ``unmatched_files``.
    """
    slot_map: dict[str, str] = {}
    unmatched: list[str] = []
    for name in filenames:
        label = extract_band_label(name)
        if label is None or label in slot_map:
            unmatched.append(name)
        else:
            slot_map[label] = name
    missing = [band for band in DSEN2_CR_BAND_ORDER if band not in slot_map]
    return slot_map, missing, unmatched


def render_rgb_preview(
    chw_image: np.ndarray,
    rgb_bands: tuple[str, str, str],
    *,
    mode: str = "enhanced",
    scientific_min: float = 0.0,
    scientific_max: float = 10000.0,
    scale: float = 1.0,
    offset: float = 0.0,
    band_order: Sequence[str] = DSEN2_CR_BAND_ORDER,
) -> np.ndarray:
    """Render a display-only uint8 ``[H, W, 3]`` image without modifying ``chw_image``.

    ``enhanced`` applies independent 2nd–98th percentile stretching per channel.
    ``scientific`` applies ``raw * scale + offset`` and maps ``[scientific_min, scientific_max]``
    linearly across all three channels without per-image adaptive stretching.
    """
    if chw_image.ndim != 3:
        raise ValueError("chw_image must have shape [C, H, W]")
    band_to_idx = {band: idx for idx, band in enumerate(band_order)}
    indices = [band_to_idx[band] for band in rgb_bands]
    height, width = chw_image.shape[1], chw_image.shape[2]
    out = np.zeros((height, width, 3), dtype=np.uint8)

    if mode == "enhanced":
        for ch_out, ch_in in enumerate(indices):
            channel = chw_image[ch_in].astype(np.float64, copy=False)
            finite = channel[np.isfinite(channel)]
            if finite.size == 0:
                continue
            lo, hi = np.percentile(finite, [2.0, 98.0])
            if hi <= lo:
                lo, hi = float(finite.min()), float(finite.max())
            if hi <= lo:
                scaled = np.zeros_like(channel)
            else:
                scaled = np.clip((channel - lo) / (hi - lo), 0.0, 1.0)
            out[:, :, ch_out] = np.round(np.nan_to_num(scaled, nan=0.0) * 255.0).astype(np.uint8)
        return out

    if mode == "scientific":
        if not np.isfinite(scale) or scale <= 0 or not np.isfinite(offset):
            raise ValueError("scale must be positive and finite, offset must be finite")
        if not np.isfinite(scientific_min) or not np.isfinite(scientific_max) or scientific_max <= scientific_min:
            raise ValueError("scientific_max must be greater than scientific_min")
        span = scientific_max - scientific_min
        for ch_out, ch_in in enumerate(indices):
            channel = chw_image[ch_in].astype(np.float64, copy=False) * scale + offset
            scaled = np.clip((channel - scientific_min) / span, 0.0, 1.0)
            out[:, :, ch_out] = np.round(np.nan_to_num(scaled, nan=0.0) * 255.0).astype(np.uint8)
        return out

    raise ValueError(f"Unsupported visualization mode: {mode}")


def render_mask_preview(mask: np.ndarray) -> np.ndarray:
    """Render a 2-D binary/class cloud mask as a high-contrast ``[H, W, 3]`` uint8 preview."""
    if mask.ndim == 3 and mask.shape[0] == 1:
        mask = mask[0]
    rgb = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
    rgb[mask == 0] = (15, 22, 16)
    rgb[mask == 1] = (192, 236, 54)
    rgb[mask == 2] = (130, 210, 255)
    return rgb


def compute_wgs84_bounds(raster_path: str | Path) -> tuple[float, float, float, float] | None:
    """Return ``(west, south, east, north)`` in EPSG:4326 for map overlay, or None."""
    with rasterio.open(raster_path) as dataset:
        if dataset.crs is None:
            return None
        bounds = dataset.bounds
        west, south, east, north = transform_bounds(
            dataset.crs,
            "EPSG:4326",
            bounds.left,
            bounds.bottom,
            bounds.right,
            bounds.top,
            densify_pts=21,
        )
        return float(west), float(south), float(east), float(north)


def compute_per_band_evaluation(
    reference: np.ndarray,
    reconstructed: np.ndarray,
    *,
    data_range: float,
    band_order: Sequence[str] = DSEN2_CR_BAND_ORDER,
) -> list[dict[str, float | str]]:
    """Compute per-band MAE, PSNR, SSIM, and bias using core metric functions."""
    rows: list[dict[str, float | str]] = []
    for idx, band in enumerate(band_order):
        metrics = calculate_all_metrics(reference[idx], reconstructed[idx], data_range=data_range)
        bias = float(np.mean(reconstructed[idx].astype(np.float64) - reference[idx].astype(np.float64)))
        rows.append(
            {
                "Band": band,
                "MAE": metrics["mae"],
                "PSNR (dB)": metrics["psnr"],
                "SSIM": metrics["ssim"],
                "Bias": bias,
            }
        )
    return rows


def normalize_binary_mask(mask: np.ndarray, cloud_value: int) -> np.ndarray:
    """Validate a single-band mask and convert it to canonical ``0=clear, 1=cloudy``."""
    if mask.ndim == 3 and mask.shape[0] == 1:
        mask = mask[0]
    if mask.ndim != 2:
        raise ValueError("Cloud mask must be 2-D [H, W] or [1, H, W].")
    if cloud_value not in (1, 255):
        raise ValueError("cloud_value must be 1 or 255.")
    valid = (mask == 0) | (mask == cloud_value)
    if not np.all(valid):
        bad = np.unique(mask[~valid])[:6].tolist()
        raise ValueError(f"Mask contains values outside {{0, {cloud_value}}}: {bad}")
    return (mask == cloud_value).astype(np.uint8)
