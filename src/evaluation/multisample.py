"""Manifest-driven, per-sample evaluation of paired SEN12MS-CR arrays."""

from __future__ import annotations

import csv
import json
import math
import re
import statistics
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.evaluation.metrics import calculate_mae, calculate_psnr
from src.inference.dsen2_cr_adapter import (
    DEFAULT_DSEN2_CR_CHECKPOINT,
    load_dsen2_cr_model,
)
from src.inference.output_reconstruction import convert_dsen2_cr_output
from src.preprocessing.dsen2_cr_input import (
    DSEN2_CR_BAND_ORDER,
    preprocess_dsen2_cr_optical,
)


MANIFEST_COLUMNS = (
    "sample_id",
    "cloudy_id",
    "target_id",
    "cloudy_path",
    "target_path",
    "band_order",
    "source",
    "mask_path",
    "mask_sample_id",
    "mask_provenance",
)
CSV_FIELDS = (
    "sample_id", "cloudy_id", "target_id", "source", "status", "error",
    "height", "width", "channels", "cloudy_dtype", "target_dtype",
    "band_order", "mask_path", "mask_provenance", "runtime_seconds", "visualization",
    "input_mae", "input_rmse", "input_psnr",
    "mae", "rmse", "psnr",
    "cloud_metrics_available", "cloud_mae", "cloud_rmse", "cloud_psnr",
    "clear_mae", "clear_rmse", "clear_psnr",
)


@dataclass(frozen=True)
class SampleRecord:
    """One paired cloudy/target sample declared in an evaluation manifest."""

    sample_id: str
    cloudy_id: str
    target_id: str
    cloudy_path: Path
    target_path: Path
    band_order: tuple[str, ...]
    source: str
    mask_path: Path | None
    mask_sample_id: str
    mask_provenance: str


def _read_manifest(path: str | Path) -> list[SampleRecord]:
    """Parse and validate IDs, file references, band order, and mask provenance."""
    manifest = Path(path)
    if not manifest.is_file():
        raise FileNotFoundError(f"evaluation manifest does not exist: {manifest}")
    records: list[SampleRecord] = []
    seen: set[str] = set()
    with manifest.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        missing_columns = set(MANIFEST_COLUMNS) - set(reader.fieldnames or ())
        if missing_columns:
            raise ValueError(f"manifest is missing columns: {sorted(missing_columns)}")
        for line_number, row in enumerate(reader, start=2):
            sample_id = (row.get("sample_id") or "").strip()
            cloudy_id = (row.get("cloudy_id") or "").strip()
            target_id = (row.get("target_id") or "").strip()
            if not sample_id or sample_id in seen:
                raise ValueError(f"manifest row {line_number} has an empty or duplicate sample_id")
            if not cloudy_id or cloudy_id != target_id or cloudy_id != sample_id:
                raise ValueError(
                    f"manifest row {line_number} must use the same exact sample identifier "
                    "for sample_id, cloudy_id, and target_id"
                )
            order = tuple(part.strip() for part in (row.get("band_order") or "").split(","))
            if order != DSEN2_CR_BAND_ORDER:
                raise ValueError(
                    f"manifest row {line_number} band_order must exactly match "
                    f"{DSEN2_CR_BAND_ORDER}"
                )
            source = (row.get("source") or "").strip()
            if not source:
                raise ValueError(f"manifest row {line_number} must identify the data source/provenance")

            def resolve(field: str, *, required: bool) -> Path | None:
                value = (row.get(field) or "").strip()
                if not value:
                    if required:
                        raise ValueError(f"manifest row {line_number} requires {field}")
                    return None
                candidate = Path(value)
                return candidate if candidate.is_absolute() else (manifest.parent / candidate).resolve()

            cloudy = resolve("cloudy_path", required=True)
            target = resolve("target_path", required=True)
            mask = resolve("mask_path", required=False)
            mask_id = (row.get("mask_sample_id") or "").strip()
            mask_source = (row.get("mask_provenance") or "").strip()
            if mask is not None and (mask_id != sample_id or not mask_source):
                raise ValueError(
                    f"manifest row {line_number} supplies a mask without matching mask_sample_id "
                    "and mask_provenance"
                )
            records.append(
                SampleRecord(
                    sample_id, cloudy_id, target_id, cloudy, target, order, source,
                    mask, mask_id, mask_source,
                )
            )
            seen.add(sample_id)
    if not records:
        raise ValueError("evaluation manifest contains no samples")
    return records


def _load_optical_pair(record: SampleRecord) -> tuple[np.ndarray, np.ndarray]:
    """Load one HWC pair and reject shape, dtype, or pixel-value ambiguity."""
    for role, path in (("cloudy", record.cloudy_path), ("target", record.target_path)):
        if not path.is_file():
            raise FileNotFoundError(f"{role} array for {record.sample_id} does not exist: {path}")
    cloudy = np.load(record.cloudy_path, allow_pickle=False)
    target = np.load(record.target_path, allow_pickle=False)
    for role, image in (("cloudy", cloudy), ("target", target)):
        if image.ndim != 3 or image.shape[-1] != 13 or min(image.shape) <= 0:
            raise ValueError(
                f"{role} sample {record.sample_id} must be non-empty HWC with 13 channels; "
                f"got shape {image.shape}"
            )
        if (
            not np.issubdtype(image.dtype, np.number)
            or np.issubdtype(image.dtype, np.complexfloating)
            or np.issubdtype(image.dtype, np.bool_)
        ):
            raise TypeError(f"{role} sample {record.sample_id} must contain real numeric values")
        if not np.isfinite(image).all():
            raise ValueError(f"{role} sample {record.sample_id} contains NaN or infinity")
    if cloudy.shape != target.shape:
        raise ValueError(
            f"cloudy and target shapes differ for {record.sample_id}: "
            f"{cloudy.shape} vs {target.shape}"
        )
    return cloudy, target


def _calculate_triplet(reference: np.ndarray, prediction: np.ndarray, *, data_range: float) -> tuple[float, float, float]:
    """Calculate MAE, RMSE, and PSNR in the supplied physical units."""
    reference64 = reference.astype(np.float64, copy=False)
    prediction64 = prediction.astype(np.float64, copy=False)
    mae = calculate_mae(reference64, prediction64)
    rmse = float(np.sqrt(np.mean(np.square(reference64 - prediction64))))
    psnr = calculate_psnr(reference64, prediction64, data_range=data_range)
    return mae, rmse, psnr


def _load_binary_mask(record: SampleRecord, shape: tuple[int, int]) -> np.ndarray | None:
    """Load a declared, matched binary mask with 1=cloudy and 0=clear."""
    if record.mask_path is None:
        return None
    if not record.mask_path.is_file():
        raise FileNotFoundError(f"mask for {record.sample_id} does not exist: {record.mask_path}")
    mask = np.load(record.mask_path, allow_pickle=False)
    if mask.ndim == 3 and mask.shape[-1] == 1:
        mask = mask[..., 0]
    if mask.shape != shape:
        raise ValueError(f"mask for {record.sample_id} must have shape {shape}; got {mask.shape}")
    if not np.isin(mask, (0, 1)).all():
        raise ValueError(f"mask for {record.sample_id} must contain only 0=clear and 1=cloudy")
    return mask.astype(np.uint8, copy=False)


def _save_comparison(
    cloudy: np.ndarray,
    prediction: np.ndarray,
    target: np.ndarray,
    destination: Path,
) -> None:
    """Save an RGB comparison with a shared display-only percentile stretch."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rgb_indices = (3, 2, 1)  # B04, B03, B02 in the declared order.
    rgb_triplets = [array[..., rgb_indices].astype(np.float32) for array in (cloudy, prediction, target)]
    # Derive one shared stretch from the target and apply it unchanged to all
    # panels, so input and prediction brightness remains directly comparable.
    target_rgb = rgb_triplets[2].reshape(-1, 3)
    lower = np.percentile(target_rgb, 2, axis=0)
    upper = np.percentile(target_rgb, 98, axis=0)
    shown = [np.clip((value - lower) / (upper - lower + 1e-8), 0, 1) for value in rgb_triplets]
    figure, axes = plt.subplots(1, 3, figsize=(15, 5))
    for axis, title, image in zip(axes, ("Cloudy input", "Reconstruction", "Cloud-free target"), shown):
        axis.imshow(image)
        axis.set_title(title)
        axis.axis("off")
    figure.suptitle("RGB display stretch shared across all three images")
    figure.tight_layout()
    figure.savefig(destination, dpi=140)
    plt.close(figure)


def _empty_row(record: SampleRecord) -> dict[str, Any]:
    """Create a CSV row with identity/provenance available before processing."""
    return {
        "sample_id": record.sample_id,
        "cloudy_id": record.cloudy_id,
        "target_id": record.target_id,
        "source": record.source,
        "status": "failed",
        "error": "",
        "height": "",
        "width": "",
        "channels": "",
        "cloudy_dtype": "",
        "target_dtype": "",
        "band_order": ",".join(record.band_order),
        "mask_path": "" if record.mask_path is None else str(record.mask_path),
        "mask_provenance": record.mask_provenance,
        "runtime_seconds": "",
        "visualization": "",
        "input_mae": "",
        "input_rmse": "",
        "input_psnr": "",
        "mae": "",
        "rmse": "",
        "psnr": "",
        "cloud_metrics_available": False,
        "cloud_mae": "",
        "cloud_rmse": "",
        "cloud_psnr": "",
        "clear_mae": "",
        "clear_rmse": "",
        "clear_psnr": "",
    }


def evaluate_manifest(
    manifest_path: str | Path,
    output_dir: str | Path,
    *,
    checkpoint_path: str | Path = DEFAULT_DSEN2_CR_CHECKPOINT,
    model: torch.nn.Module | None = None,
    device: str | torch.device = "cpu",
    data_range: float = 10000.0,
    visual_sample_count: int = 3,
) -> dict[str, Any]:
    """Evaluate each manifest pair independently and write CSV/JSON reports.

    Manifest columns are documented in ``docs/MULTISAMPLE_EVALUATION.md``.
    Failed samples are retained as rows with ``status=failed`` and an error;
    they are never silently dropped. Inputs are HWC NumPy files, with an
    explicit canonical band order and matching cloudy/target IDs. Metrics use
    raw optical units and the explicit ``data_range``. Optional masks require
    matching IDs and provenance, and must use binary 0=clear/1=cloudy labels.

    A supplied model allows lightweight controlled integration tests. Without
    one, the existing DSen2-CR loader loads the local checkpoint once.
    Existing report files are protected: choose a fresh directory instead of
    overwriting previous evaluation output.
    """
    if not np.isfinite(data_range) or data_range <= 0:
        raise ValueError("data_range must be finite and greater than zero")
    if isinstance(visual_sample_count, bool) or not isinstance(visual_sample_count, int) or visual_sample_count < 0:
        raise ValueError("visual_sample_count must be a non-negative integer")
    records = _read_manifest(manifest_path)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    report_paths = (destination / "metrics.csv", destination / "summary.json")
    collisions = [path for path in report_paths if path.exists()]
    if collisions:
        raise FileExistsError(f"refusing to overwrite existing evaluation report: {collisions[0]}")

    target_device = torch.device(device)
    used_injected_model = model is not None
    if model is None:
        model = load_dsen2_cr_model(checkpoint_path, device=target_device)
    else:
        model = model.to(target_device)
    model.eval()

    rows: list[dict[str, Any]] = []
    visual_count = 0
    for record in records:
        row = _empty_row(record)
        started = time.perf_counter()
        try:
            cloudy, target = _load_optical_pair(record)
            height, width, channels = cloudy.shape
            mask = _load_binary_mask(record, (height, width))

            prepared_chw = preprocess_dsen2_cr_optical(
                cloudy,
                channel_axis=-1,
                band_names=record.band_order,
            )
            input_tensor = torch.from_numpy(prepared_chw).unsqueeze(0).to(target_device)
            with torch.inference_mode():
                output = model(input_tensor)
            if not isinstance(output, torch.Tensor) or tuple(output.shape) != (1, 13, height, width):
                raise ValueError(
                    f"model output must have shape {(1, 13, height, width)}; "
                    f"got {getattr(output, 'shape', None)}"
                )
            if not output.is_floating_point() or not torch.isfinite(output).all():
                raise ValueError("model output must contain finite floating-point values")
            reconstructed_hwc = convert_dsen2_cr_output(
                output[0].detach().cpu().numpy(), clipping="none"
            ).transpose(1, 2, 0)

            target_chw = target.transpose(2, 0, 1)
            input_chw = cloudy.transpose(2, 0, 1)
            input_mae, input_rmse, input_psnr = _calculate_triplet(
                target_chw, input_chw, data_range=data_range
            )
            mae, rmse, psnr = _calculate_triplet(
                target_chw, reconstructed_hwc.transpose(2, 0, 1), data_range=data_range
            )
            row.update(
                status="success",
                height=height,
                width=width,
                channels=channels,
                cloudy_dtype=str(cloudy.dtype),
                target_dtype=str(target.dtype),
                input_mae=input_mae,
                input_rmse=input_rmse,
                input_psnr=input_psnr,
                mae=mae,
                rmse=rmse,
                psnr=psnr,
            )
            if mask is not None:
                row["cloud_metrics_available"] = True
                for prefix, selection in (("cloud", mask == 1), ("clear", mask == 0)):
                    if selection.any():
                        region_ref = target_chw[:, selection]
                        region_pred = reconstructed_hwc.transpose(2, 0, 1)[:, selection]
                        region_mae, region_rmse, region_psnr = _calculate_triplet(
                            region_ref, region_pred, data_range=data_range
                        )
                        row[f"{prefix}_mae"] = region_mae
                        row[f"{prefix}_rmse"] = region_rmse
                        row[f"{prefix}_psnr"] = region_psnr

            if visual_count < visual_sample_count:
                safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", record.sample_id)
                visual_path = destination / f"{safe_id}_comparison.png"
                if visual_path.exists():
                    raise FileExistsError(f"refusing to overwrite visualization: {visual_path}")
                _save_comparison(cloudy, reconstructed_hwc, target, visual_path)
                row["visualization"] = visual_path.name
                visual_count += 1
            row["runtime_seconds"] = round(time.perf_counter() - started, 6)
            print(f"SUCCESS {record.sample_id}: MAE={mae:.4f} RMSE={rmse:.4f} PSNR={psnr:.4f} dB")
        except Exception as exc:  # record each sample failure in the report
            row["status"] = "failed"
            row["error"] = f"{type(exc).__name__}: {exc}"
            row["runtime_seconds"] = round(time.perf_counter() - started, 6)
            print(f"FAILED {record.sample_id}: {row['error']}")
        rows.append(row)

    with report_paths[0].open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    successful = [row for row in rows if row["status"] == "success"]
    aggregate: dict[str, dict[str, float] | None] = {}
    for metric in (
        "mae", "rmse", "psnr", "input_mae", "input_rmse", "input_psnr",
        "cloud_mae", "cloud_rmse", "cloud_psnr", "clear_mae", "clear_rmse", "clear_psnr",
    ):
        values = [float(row[metric]) for row in successful if row[metric] != ""]

        def json_number(value: float) -> float | str:
            if math.isnan(value):
                return "NaN"
            if math.isinf(value):
                return "Infinity" if value > 0 else "-Infinity"
            return float(value)

        aggregate[metric] = (
            {
                "mean": json_number(statistics.fmean(values)),
                "median": json_number(statistics.median(values)),
                "std_population": json_number(statistics.pstdev(values)),
            }
            if values
            else None
        )
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "manifest": str(Path(manifest_path).resolve()),
        "checkpoint": "injected model" if used_injected_model else str(Path(checkpoint_path).resolve()),
        "data_range": data_range,
        "band_order": list(DSEN2_CR_BAND_ORDER),
        "band_order_source": "manifest declaration; NumPy arrays do not embed band labels",
        "sample_count": len(rows),
        "successful_samples": len(successful),
        "failed_samples": len(rows) - len(successful),
        "sample_ids": [row["sample_id"] for row in rows],
        "cloud_mask_samples": sum(bool(row["cloud_metrics_available"]) for row in successful),
        "aggregate_metrics": aggregate,
        "failure_details": [
            {"sample_id": row["sample_id"], "error": row["error"]}
            for row in rows if row["status"] != "success"
        ],
        "metrics_csv": report_paths[0].name,
    }
    with report_paths[1].open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
    return summary


__all__ = ["MANIFEST_COLUMNS", "SampleRecord", "evaluate_manifest"]
