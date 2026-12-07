"""Scientific reconstruction evaluation metrics for Sentinel-2 cloud removal."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


EvaluationScope = Literal["whole_image", "cloud_region"]
UnitMode = Literal["auto_0_1", "native_0_10000", "raw"]


@dataclass(frozen=True)
class BandMetric:
    """Reconstruction metrics for a single spectral band."""

    band: str
    mae: float
    rmse: float
    psnr: float
    pixel_count: int


@dataclass(frozen=True)
class EvaluationResult:
    """Aggregated and per-band reconstruction metrics over an evaluation mask."""

    scope: EvaluationScope
    mae: float
    rmse: float
    psnr: float
    pixel_count: int
    data_range: float
    unit_label: str
    per_band: tuple[BandMetric, ...]


def infer_reflectance_scale(image: np.ndarray, valid: np.ndarray) -> float:
    """Return 10000.0 if reflectance looks 0-1 scaled, else 1.0."""
    if not np.any(valid):
        return 1.0
    band_p99 = [float(np.percentile(image[band, valid], 99)) for band in range(image.shape[0])]
    return 10_000.0 if float(np.median(band_p99)) <= 1.5 else 1.0


def normalize_for_evaluation(
    predicted: np.ndarray,
    reference: np.ndarray,
    valid: np.ndarray,
    unit_mode: UnitMode = "auto_0_1",
) -> tuple[np.ndarray, np.ndarray, float, str]:
    """Align predicted and reference arrays to a consistent scale and data range.

    Returns ``(pred_scaled, ref_scaled, data_range, unit_label)``.
    """
    pred = np.asarray(predicted, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)

    if unit_mode == "auto_0_1":
        pred_scale = infer_reflectance_scale(pred, valid)
        ref_scale = infer_reflectance_scale(ref, valid)
        # Convert both to [0, 1] reflectance
        pred_out = pred * (1.0 if pred_scale == 10_000.0 else 1.0 / 10_000.0)
        ref_out = ref * (1.0 if ref_scale == 10_000.0 else 1.0 / 10_000.0)
        return pred_out, ref_out, 1.0, "Reflectance (0–1)"

    if unit_mode == "native_0_10000":
        pred_scale = infer_reflectance_scale(pred, valid)
        ref_scale = infer_reflectance_scale(ref, valid)
        pred_out = pred * pred_scale
        ref_out = ref * ref_scale
        return pred_out, ref_out, 10_000.0, "L1C scaled (0–10,000)"

    if unit_mode == "raw":
        finite_ref = ref[:, valid]
        finite_pred = pred[:, valid]
        ref_max = float(np.nanmax(finite_ref)) if finite_ref.size else 1.0
        ref_min = float(np.nanmin(finite_ref)) if finite_ref.size else 0.0
        pred_max = float(np.nanmax(finite_pred)) if finite_pred.size else 1.0
        pred_min = float(np.nanmin(finite_pred)) if finite_pred.size else 0.0
        data_range = max(ref_max - ref_min, pred_max - pred_min, 1e-6)
        return pred, ref, data_range, "Raw input units"

    raise ValueError(f"Unsupported unit_mode: {unit_mode}")


def _scalar_metrics(diff: np.ndarray, data_range: float) -> tuple[float, float, float]:
    """Compute (MAE, RMSE, PSNR) from a 1D or ND error array."""
    abs_err = np.abs(diff)
    sq_err = np.square(diff)
    mae = float(np.mean(abs_err))
    mse = float(np.mean(sq_err))
    rmse = float(np.sqrt(mse))
    if mse <= 0.0:
        psnr = float("inf")
    else:
        psnr = float(10.0 * np.log10((data_range ** 2) / mse))
    return mae, rmse, psnr


def compute_reconstruction_metrics(
    predicted: np.ndarray,
    reference: np.ndarray,
    valid_mask: np.ndarray,
    band_names: tuple[str, ...],
    *,
    scope: EvaluationScope = "whole_image",
    cloud_mask: np.ndarray | None = None,
    unit_mode: UnitMode = "auto_0_1",
) -> EvaluationResult:
    """Compute overall and per-band MAE, RMSE, and PSNR on shared valid pixels.

    Args:
        predicted: Reconstructed image array of shape ``[C, H, W]``.
        reference: Reference image array of shape ``[C, H, W]``.
        valid_mask: Boolean mask of shared valid pixels ``[H, W]``.
        band_names: Ordered band names of length ``C``.
        scope: ``"whole_image"`` or ``"cloud_region"``.
        cloud_mask: Boolean mask ``[H, W]`` of target cloud pixels, required when
            ``scope == "cloud_region"``.
        unit_mode: Reflectance scaling mode for evaluation and PSNR ``data_range``.
    """
    pred = np.asarray(predicted, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    valid = np.asarray(valid_mask, dtype=bool)

    if pred.ndim != 3 or ref.ndim != 3:
        raise ValueError("Predicted and reference images must have shape [bands, height, width].")
    if pred.shape != ref.shape:
        raise ValueError(f"Shape mismatch: predicted {pred.shape} vs reference {ref.shape}.")
    if valid.shape != pred.shape[1:]:
        raise ValueError(f"Valid mask shape {valid.shape} does not match image grid {pred.shape[1:]}.")
    if len(band_names) != pred.shape[0]:
        raise ValueError(f"Expected {pred.shape[0]} band names, got {len(band_names)}.")

    eval_mask = valid & np.all(np.isfinite(pred), axis=0) & np.all(np.isfinite(ref), axis=0)
    if scope == "cloud_region":
        if cloud_mask is None:
            raise ValueError("Cloud-region evaluation requires a validated target cloud mask.")
        cloud_bool = np.asarray(cloud_mask, dtype=bool)
        if cloud_bool.shape != eval_mask.shape:
            raise ValueError("Cloud mask dimensions do not match the image grid.")
        eval_mask = eval_mask & cloud_bool
    elif scope != "whole_image":
        raise ValueError(f"Unsupported evaluation scope: {scope}")

    pixel_count = int(np.count_nonzero(eval_mask))
    if pixel_count == 0:
        if scope == "cloud_region":
            raise ValueError("No valid shared pixels overlap the target cloud mask.")
        raise ValueError("No valid shared pixels overlap between reconstruction and reference.")

    pred_scaled, ref_scaled, data_range, unit_label = normalize_for_evaluation(
        pred, ref, eval_mask, unit_mode=unit_mode
    )

    diff_all = pred_scaled[:, eval_mask] - ref_scaled[:, eval_mask]
    overall_mae, overall_rmse, overall_psnr = _scalar_metrics(diff_all, data_range)

    per_band: list[BandMetric] = []
    for band_idx, band_name in enumerate(band_names):
        b_mae, b_rmse, b_psnr = _scalar_metrics(diff_all[band_idx], data_range)
        per_band.append(
            BandMetric(
                band=band_name,
                mae=b_mae,
                rmse=b_rmse,
                psnr=b_psnr,
                pixel_count=pixel_count,
            )
        )

    return EvaluationResult(
        scope=scope,
        mae=overall_mae,
        rmse=overall_rmse,
        psnr=overall_psnr,
        pixel_count=pixel_count,
        data_range=data_range,
        unit_label=unit_label,
        per_band=tuple(per_band),
    )


__all__ = [
    "BandMetric",
    "EvaluationResult",
    "EvaluationScope",
    "UnitMode",
    "compute_reconstruction_metrics",
    "infer_reflectance_scale",
    "normalize_for_evaluation",
]
