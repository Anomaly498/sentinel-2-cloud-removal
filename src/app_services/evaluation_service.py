"""Evaluation helpers that delegate whole-image metrics to core functions."""

from __future__ import annotations

from numbers import Real

import numpy as np

from src.evaluation.metrics import calculate_all_metrics, calculate_mae, calculate_psnr


def evaluate_reconstruction(
    reference: np.ndarray,
    reconstructed: np.ndarray,
    *,
    data_range: Real,
    cloud_mask: np.ndarray | None = None,
) -> dict[str, object]:
    """Compute global metrics and optional cloudy/clear region metrics.

    A supplied mask must be a binary ``[H,W]`` or ``[1,H,W]`` array with
    ``1=cloudy`` and ``0=clear``. Without a trustworthy mask only global
    metrics are returned and ``cloud_region_metrics_available`` is false.
    Regional MAE and PSNR use only selected pixels and the explicit shared
    data range; region SSIM is omitted because disconnected masked pixels do
    not form a valid spatial image.
    """
    if not isinstance(reference, np.ndarray) or reference.ndim != 3:
        raise ValueError("reference must be a channel-first [C,H,W] NumPy array")
    if not isinstance(reconstructed, np.ndarray) or reconstructed.shape != reference.shape:
        raise ValueError("reconstructed must have exactly the same [C,H,W] shape as reference")
    global_residuals = reference.astype(np.float64) - reconstructed.astype(np.float64)
    result: dict[str, object] = {
        "global": calculate_all_metrics(reference, reconstructed, data_range=data_range),
        "global_rmse": float(np.sqrt(np.mean(np.square(global_residuals)))),
        "cloud_region_metrics_available": False,
        "cloudy": None,
        "clear": None,
        "cloud_region_metrics_message": "No trustworthy cloud mask supplied; cloud-specific metrics are unavailable.",
    }
    if cloud_mask is None:
        return result
    if not isinstance(cloud_mask, np.ndarray):
        raise TypeError("cloud_mask must be a NumPy array or None")
    if cloud_mask.ndim == 3 and cloud_mask.shape[0] == 1:
        cloud_mask = cloud_mask[0]
    if cloud_mask.ndim != 2 or cloud_mask.shape != reference.shape[1:]:
        raise ValueError("cloud_mask must have shape [H,W] matching the images")
    if not np.isin(cloud_mask, (0, 1)).all():
        raise ValueError("cloud_mask must contain only binary labels: 1=cloudy, 0=clear")

    regional: dict[str, dict[str, float] | None] = {}
    for name, selector in (("cloudy", cloud_mask == 1), ("clear", cloud_mask == 0)):
        if not selector.any():
            regional[name] = None
            continue
        ref_pixels = reference[:, selector]
        output_pixels = reconstructed[:, selector]
        residuals = ref_pixels.astype(np.float64) - output_pixels.astype(np.float64)
        regional[name] = {
            "mae": calculate_mae(ref_pixels, output_pixels),
            "rmse": float(np.sqrt(np.mean(np.square(residuals)))),
            "psnr": calculate_psnr(ref_pixels, output_pixels, data_range=data_range),
        }
    result.update(
        cloud_region_metrics_available=True,
        cloudy=regional["cloudy"],
        clear=regional["clear"],
        cloud_region_metrics_message=None,
    )
    return result


def evaluate_reconstruction_report(
    cloudy_input: np.ndarray,
    reference: np.ndarray,
    reconstructed: np.ndarray,
    *,
    data_range: Real,
    band_names: tuple[str, ...] | list[str],
    cloud_mask: np.ndarray | None = None,
) -> dict[str, object]:
    """Return pooled and per-band records used by the dashboard evaluation UI.

    Each band is scored from its actual cloudy, reference, and reconstructed
    pixels. Summary metrics pool all valid band-pixel pairs, matching the
    dashboard's published definition. A cloud region is included only when
    the caller supplies a validated binary mask. No acquisition or mask
    semantics are inferred here.
    """
    arrays = (cloudy_input, reference, reconstructed)
    if any(not isinstance(array, np.ndarray) or array.ndim != 3 for array in arrays):
        raise ValueError("cloudy_input, reference, and reconstructed must be [C,H,W] NumPy arrays")
    if not (cloudy_input.shape == reference.shape == reconstructed.shape):
        raise ValueError("cloudy_input, reference, and reconstructed must have identical shapes")
    if not band_names or len(band_names) != reference.shape[0]:
        raise ValueError("band_names must provide one label per channel")
    if any(not np.isfinite(array).all() for array in arrays):
        raise ValueError("evaluation rasters contain non-finite values; resolve nodata explicitly first")
    base = evaluate_reconstruction(reference, reconstructed, data_range=data_range, cloud_mask=cloud_mask)

    def score(cloudy_values: np.ndarray, output_values: np.ndarray, target_values: np.ndarray) -> dict[str, float | int | None | str]:
        count = int(target_values.size)
        if count == 0:
            return {
                "valid_band_pixels": 0, "cloudy_mae": None, "reconstructed_mae": None,
                "mae_improvement": None, "improvement_percent": None,
                "reconstructed_rmse": None, "psnr": None, "psnr_status": "unavailable", "bias": None,
            }
        cloudy_row = cloudy_values.reshape(1, count)
        output_row = output_values.reshape(1, count)
        target_row = target_values.reshape(1, count)
        cloudy_mae = calculate_mae(cloudy_row, target_row)
        reconstructed_mae = calculate_mae(output_row, target_row)
        residuals = output_values.astype(np.float64) - target_values.astype(np.float64)
        mse = float(np.mean(np.square(residuals)))
        improvement = cloudy_mae - reconstructed_mae
        return {
            "valid_band_pixels": count,
            "cloudy_mae": cloudy_mae,
            "reconstructed_mae": reconstructed_mae,
            "mae_improvement": improvement,
            "improvement_percent": None if cloudy_mae == 0 else improvement / cloudy_mae * 100.0,
            "reconstructed_rmse": float(np.sqrt(mse)),
            "psnr": calculate_psnr(output_row, target_row, data_range=data_range),
            "psnr_status": "perfect" if mse == 0 else "finite",
            "bias": float(np.mean(residuals)),
        }

    def region(selector: np.ndarray | None, label: str, reason: str | None = None) -> dict[str, object]:
        if selector is None:
            return {"scope": label, "status": "unavailable", "reason": reason, "per_band": [], "summary": None}
        rows: list[dict[str, object]] = []
        for index, name in enumerate(band_names):
            rows.append({"band": name, **score(
                cloudy_input[index][selector], reconstructed[index][selector], reference[index][selector]
            )})
        valid_rows = [row for row in rows if row["valid_band_pixels"]]
        if not valid_rows:
            return {"scope": label, "status": "unavailable", "reason": "No pixels exist in this evaluation region.", "per_band": [], "summary": None}
        summary_count = sum(int(row["valid_band_pixels"]) for row in valid_rows)
        cloudy_abs = sum(float(row["cloudy_mae"]) * int(row["valid_band_pixels"]) for row in valid_rows)
        output_abs = sum(float(row["reconstructed_mae"]) * int(row["valid_band_pixels"]) for row in valid_rows)
        squared = sum(float(row["reconstructed_rmse"]) ** 2 * int(row["valid_band_pixels"]) for row in valid_rows)
        signed = sum(float(row["bias"]) * int(row["valid_band_pixels"]) for row in valid_rows)
        cloudy_mae = cloudy_abs / summary_count
        reconstructed_mae = output_abs / summary_count
        mse = squared / summary_count
        summary = {
            "valid_band_pixels": summary_count,
            "cloudy_mae": cloudy_mae,
            "reconstructed_mae": reconstructed_mae,
            "mae_improvement": cloudy_mae - reconstructed_mae,
            "improvement_percent": None if cloudy_mae == 0 else (cloudy_mae - reconstructed_mae) / cloudy_mae * 100.0,
            "reconstructed_rmse": float(np.sqrt(mse)),
            "psnr": float("inf") if mse == 0 else float(20.0 * np.log10(float(data_range)) - 10.0 * np.log10(mse)),
            "psnr_status": "perfect" if mse == 0 else "finite",
            "bias": signed / summary_count,
        }
        return {"scope": label, "status": "available", "reason": None, "per_band": rows, "summary": summary}

    whole_selector = np.ones(reference.shape[1:], dtype=bool)
    whole = region(whole_selector, "whole-image")
    cloud = None if cloud_mask is None else cloud_mask == 1
    cloud_region = region(cloud, "cloud-region", base["cloud_region_metrics_message"])
    result = dict(base)
    result["whole_image"] = whole
    result["cloud_region"] = cloud_region
    return result
