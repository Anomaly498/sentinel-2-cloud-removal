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
    result: dict[str, object] = {
        "global": calculate_all_metrics(reference, reconstructed, data_range=data_range),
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
        regional[name] = {
            "mae": calculate_mae(ref_pixels, output_pixels),
            "psnr": calculate_psnr(ref_pixels, output_pixels, data_range=data_range),
        }
    result.update(
        cloud_region_metrics_available=True,
        cloudy=regional["cloudy"],
        clear=regional["clear"],
        cloud_region_metrics_message=None,
    )
    return result
