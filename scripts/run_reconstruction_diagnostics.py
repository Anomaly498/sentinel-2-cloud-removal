"""Run reproducible whole-image diagnostics for p100, p101, and p102.

The script reads existing HWC cloudy/target NumPy arrays, applies the
checkpoint-specific optical preprocessing, runs the local CARL and Plain
checkpoints, and writes predictions and diagnostic artifacts only below
``outputs/reconstruction_diagnostics``. It never reads targets as model
inputs and never writes to the source sample directories.

Example::

    python scripts/run_reconstruction_diagnostics.py

The band names in the CSV and plots follow the project's declared DSen2-CR
order. The source arrays have no embedded band labels, so this naming
convention is not independent verification of their channel identity.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.dsen2_cr import DSen2CR, load_dsen2_cr_hdf5_weights
from src.preprocessing.dsen2_cr_input import (
    DSEN2_CR_BAND_ORDER,
    preprocess_dsen2_cr_optical,
)


ROOT = PROJECT_ROOT
SAMPLES = {
    "p100": ROOT / "data/raw/sen12ms-cr/sample",
    "p101": ROOT / "data/raw/sen12ms-cr/hf_recovered/spring_scene1_p101",
    "p102": ROOT / "data/raw/sen12ms-cr/hf_recovered/spring_scene1_p102",
}
CHECKPOINTS = {
    "carl": ROOT / "checkpoints/model_noSARcarl.hdf5",
    "plain": ROOT / "checkpoints/model_noSARplain.hdf5",
}
OUT = ROOT / "outputs/reconstruction_diagnostics"
PEAK = 10000.0
RGB_INDICES = (3, 2, 1)  # project-declared B04/B03/B02, shown R/G/B


def _sha256(path: Path) -> str:
    """Return the SHA-256 digest of a file without changing it."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_csv(path: Path, rows: list[dict]) -> None:
    """Write a list of uniform dictionaries as a UTF-8 CSV file."""
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _metric_values(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    """Calculate unmasked metrics in original optical data units."""
    difference = prediction.astype(np.float64) - target.astype(np.float64)
    absolute = np.abs(difference)
    rmse = float(np.sqrt(np.mean(difference * difference)))
    return {
        "mae": float(np.mean(absolute)),
        "rmse": rmse,
        "psnr_db": float("inf") if rmse == 0 else float(20 * np.log10(PEAK / rmse)),
        "mean_signed_bias": float(np.mean(difference)),
        "median_absolute_error": float(np.median(absolute)),
        "p90_absolute_error": float(np.percentile(absolute, 90)),
        "p95_absolute_error": float(np.percentile(absolute, 95)),
        "prediction_below_zero_percent": float(np.mean(prediction < 0) * 100),
        "prediction_above_10000_percent": float(np.mean(prediction > PEAK) * 100),
    }


def _rgb_display(image: np.ndarray, limits: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Create an RGB display using the same target-derived per-channel stretch."""
    values = image[..., RGB_INDICES].astype(np.float32)
    low, high = limits
    return np.clip((values - low) / np.maximum(high - low, 1.0), 0.0, 1.0)


def _regional_rows(
    sample: str, checkpoint: str, clipping: str, prediction: np.ndarray, target: np.ndarray
) -> list[dict]:
    """Return 4x4 cells, upper/lower halves, and edge/interior metrics."""
    rows: list[dict] = []
    height, width, _ = prediction.shape
    for grid_row in range(4):
        for grid_col in range(4):
            y0, y1 = grid_row * height // 4, (grid_row + 1) * height // 4
            x0, x1 = grid_col * width // 4, (grid_col + 1) * width // 4
            result = _metric_values(prediction[y0:y1, x0:x1], target[y0:y1, x0:x1])
            rows.append({
                "sample": sample, "checkpoint": checkpoint, "clipping": clipping,
                "region": f"grid_r{grid_row + 1}_c{grid_col + 1}", **result,
            })
    for label, ys in (("upper_half", slice(0, height // 2)), ("lower_half", slice(height // 2, height))):
        rows.append({"sample": sample, "checkpoint": checkpoint, "clipping": clipping,
                     "region": label, **_metric_values(prediction[ys], target[ys])})
    edge = np.zeros((height, width), dtype=bool)
    edge[:8] = edge[-8:] = True
    edge[:, :8] = edge[:, -8:] = True
    for label, selector in (("outer_8_pixel_edge", edge), ("interior_excluding_8_pixel_edge", ~edge)):
        rows.append({"sample": sample, "checkpoint": checkpoint, "clipping": clipping,
                     "region": label, **_metric_values(prediction[selector], target[selector])})
    return rows


def _per_band_rows(sample: str, checkpoint: str, clipping: str,
                   prediction: np.ndarray, target: np.ndarray) -> list[dict]:
    """Calculate target/prediction distributions and errors for each band."""
    rows = []
    for channel, name in enumerate(DSEN2_CR_BAND_ORDER):
        pred = prediction[..., channel].astype(np.float64)
        ref = target[..., channel].astype(np.float64)
        diff = pred - ref
        target_mean, pred_mean = float(ref.mean()), float(pred.mean())
        if np.std(ref) == 0 or np.std(pred) == 0:
            correlation = float("nan")
        else:
            correlation = float(np.corrcoef(ref.ravel(), pred.ravel())[0, 1])
        rmse = float(np.sqrt(np.mean(diff * diff)))
        rows.append({
            "sample": sample, "checkpoint": checkpoint, "clipping": clipping,
            "band_index_zero_based": channel, "band_declared_name": name,
            "target_mean": target_mean, "target_median": float(np.median(ref)),
            "target_std": float(np.std(ref)), "prediction_mean": pred_mean,
            "prediction_median": float(np.median(pred)), "prediction_std": float(np.std(pred)),
            "signed_bias": float(diff.mean()), "mae": float(np.abs(diff).mean()),
            "rmse": rmse, "psnr_db": float("inf") if rmse == 0 else float(20 * np.log10(PEAK / rmse)),
            "correlation": correlation,
            "prediction_to_target_mean_ratio": float(pred_mean / target_mean) if target_mean != 0 else float("nan"),
            "prediction_below_zero_percent": float(np.mean(pred < 0) * 100),
            "prediction_above_10000_percent": float(np.mean(pred > PEAK) * 100),
        })
    return rows


def _make_visualizations(sample: str, cloudy: np.ndarray, target: np.ndarray,
                         outputs: dict[str, np.ndarray]) -> dict[str, float]:
    """Write RGB comparisons and comparable spatial error maps for both models."""
    figure_dir = OUT / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    low = np.percentile(target[..., RGB_INDICES], 2, axis=(0, 1))
    high = np.percentile(target[..., RGB_INDICES], 98, axis=(0, 1))
    limits = (low, high)

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
    images = [("Cloudy input", cloudy), ("Carl reconstruction", outputs["carl"]),
              ("Plain reconstruction", outputs["plain"]), ("Cloud-free target", target)]
    for axis, (title, image) in zip(axes, images):
        axis.imshow(_rgb_display(image, limits))
        axis.set_title(title)
        axis.axis("off")
    fig.suptitle(f"{sample} — RGB using one target-derived stretch")
    fig.tight_layout()
    fig.savefig(figure_dir / f"{sample}_rgb_comparison.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    error_maps = {key: image.astype(np.float64) - target.astype(np.float64)
                  for key, image in outputs.items()}
    abs_limit = float(np.percentile(np.concatenate([
        np.abs(error_maps["carl"]).mean(axis=2).ravel(),
        np.abs(error_maps["plain"]).mean(axis=2).ravel(),
    ]), 99.5))
    signed_limit = float(np.percentile(np.abs(np.concatenate([
        error_maps["carl"].mean(axis=2).ravel(),
        error_maps["plain"].mean(axis=2).ravel(),
    ])), 99.5))
    rgb_limit = float(np.percentile(np.concatenate([
        np.abs(error_maps[key][..., RGB_INDICES]).ravel() for key in ("carl", "plain")
    ]), 99.5))
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for row, key in enumerate(("carl", "plain")):
        signed = error_maps[key]
        maps = [
            (np.abs(signed).mean(axis=2), "Mean absolute error across 13 bands", "magma", 0, abs_limit),
            (signed.mean(axis=2), "Mean signed error across 13 bands", "coolwarm", -signed_limit, signed_limit),
            (np.clip(np.abs(signed[..., RGB_INDICES]) / max(rgb_limit, 1), 0, 1),
             "RGB absolute error (B04/B03/B02)", None, 0, 1),
        ]
        for col, (array, title, cmap, vmin, vmax) in enumerate(maps):
            ax = axes[row, col]
            if cmap is None:
                ax.imshow(array)
            else:
                ax.imshow(array, cmap=cmap, vmin=vmin, vmax=vmax)
            ax.set_title(f"{key.title()} — {title}")
            ax.axis("off")
    fig.suptitle(f"{sample} — comparable spatial errors; common scales across checkpoints")
    fig.tight_layout()
    fig.savefig(figure_dir / f"{sample}_spatial_errors.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    return {"abs_mean_map_common_vmax": abs_limit,
            "signed_mean_map_common_abs_vmax": signed_limit,
            "rgb_abs_common_vmax": rgb_limit}


def run(out_dir: Path = OUT, threads: int = 4) -> None:
    """Run six inferences and write prediction arrays, CSVs, figures, JSON."""
    global OUT
    OUT = out_dir.resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(threads)
    overall_rows: list[dict] = []
    band_rows: list[dict] = []
    regional_rows: list[dict] = []
    runtime_rows: list[dict] = []
    cloudy_rows: list[dict] = []
    all_outputs: dict[str, dict[str, np.ndarray]] = {}
    all_cloudy: dict[str, np.ndarray] = {}
    all_targets: dict[str, np.ndarray] = {}
    prediction_dir = OUT / "predictions"
    prediction_dir.mkdir(exist_ok=True)

    for sample, folder in SAMPLES.items():
        cloudy = np.load(folder / "cloudy.npy", allow_pickle=False)
        target = np.load(folder / "target.npy", allow_pickle=False)
        if cloudy.shape != target.shape or cloudy.ndim != 3 or cloudy.shape[-1] != 13:
            raise ValueError(f"{sample}: expected matching HWC arrays with 13 channels; got {cloudy.shape}, {target.shape}")
        if not np.isfinite(cloudy).all() or not np.isfinite(target).all():
            raise ValueError(f"{sample}: cloudy or target array contains non-finite values")
        all_cloudy[sample], all_targets[sample] = cloudy, target
        cloudy_metrics = _metric_values(cloudy, target)
        cloudy_rows.append({"sample": sample, "source": "cloudy_input_unclipped", **cloudy_metrics})
        all_outputs[sample] = {}

    for checkpoint_name, checkpoint_path in CHECKPOINTS.items():
        if not checkpoint_path.is_file():
            raise FileNotFoundError(checkpoint_path)
        model = DSen2CR()
        load_dsen2_cr_hdf5_weights(model, checkpoint_path)
        model.eval()
        for sample, folder in SAMPLES.items():
            started = time.perf_counter()
            try:
                chw = preprocess_dsen2_cr_optical(
                    all_cloudy[sample], channel_axis=-1, band_names=DSEN2_CR_BAND_ORDER
                )
                tensor = torch.from_numpy(np.ascontiguousarray(chw)).unsqueeze(0)
                with torch.inference_mode():
                    output = model(tensor).squeeze(0).cpu().numpy()
                prediction = np.moveaxis(output, 0, -1).astype(np.float32) * np.float32(2000.0)
                if prediction.shape != all_targets[sample].shape or not np.isfinite(prediction).all():
                    raise ValueError(f"unexpected or non-finite model output: {prediction.shape}")
                np.save(prediction_dir / f"{checkpoint_name}_{sample}_unclipped.npy", prediction)
                all_outputs[sample][checkpoint_name] = prediction
                elapsed = time.perf_counter() - started
                runtime_rows.append({"sample": sample, "checkpoint": checkpoint_name,
                                     "status": "success", "runtime_seconds": elapsed, "error": ""})
                print(f"{checkpoint_name} {sample}: success in {elapsed:.2f}s")
            except Exception as error:
                elapsed = time.perf_counter() - started
                runtime_rows.append({"sample": sample, "checkpoint": checkpoint_name,
                                     "status": "failure", "runtime_seconds": elapsed,
                                     "error": f"{type(error).__name__}: {error}"})
                print(f"{checkpoint_name} {sample}: FAILED — {type(error).__name__}: {error}")
        del model

    if any(set(all_outputs[sample]) != {"carl", "plain"} for sample in SAMPLES):
        raise RuntimeError("One or more inference runs failed; see runtime_failures.csv")

    for sample, target in all_targets.items():
        cloudy_rows_for_sample = next(x for x in cloudy_rows if x["sample"] == sample)
        for checkpoint, unclipped in all_outputs[sample].items():
            for clipping, prediction in (("none", unclipped),
                                         ("clip_0_10000", np.clip(unclipped, 0, PEAK))):
                metrics = _metric_values(prediction, target)
                overall_rows.append({"sample": sample, "checkpoint": checkpoint,
                                     "clipping": clipping, **metrics,
                                     "cloudy_input_mae": cloudy_rows_for_sample["mae"],
                                     "mae_change_vs_cloudy_percent":
                                     (cloudy_rows_for_sample["mae"] - metrics["mae"])
                                     / cloudy_rows_for_sample["mae"] * 100})
                band_rows.extend(_per_band_rows(sample, checkpoint, clipping, prediction, target))
                regional_rows.extend(_regional_rows(sample, checkpoint, clipping, prediction, target))

    comparisons = []
    for sample in SAMPLES:
        for clipping in ("none", "clip_0_10000"):
            carl = all_outputs[sample]["carl"]
            plain = all_outputs[sample]["plain"]
            if clipping == "clip_0_10000":
                carl, plain = np.clip(carl, 0, PEAK), np.clip(plain, 0, PEAK)
            target = all_targets[sample]
            carl_error = np.abs(carl.astype(np.float64) - target)
            plain_error = np.abs(plain.astype(np.float64) - target)
            comparisons.append({
                "sample": sample, "clipping": clipping,
                "carl_mae": float(carl_error.mean()), "plain_mae": float(plain_error.mean()),
                "carl_minus_plain_mae": float(carl_error.mean() - plain_error.mean()),
                "mean_abs_prediction_difference": float(np.abs(carl.astype(np.float64) - plain).mean()),
                "rmse_prediction_difference": float(np.sqrt(np.mean((carl.astype(np.float64) - plain) ** 2))),
                "prediction_difference_over_carl_target_mae_percent":
                float(np.abs(carl.astype(np.float64) - plain).mean() / carl_error.mean() * 100),
                "pixels_carl_lower_abs_error_percent": float(np.mean(carl_error < plain_error) * 100),
                "pixels_plain_lower_abs_error_percent": float(np.mean(plain_error < carl_error) * 100),
                "pixels_tied_abs_error_percent": float(np.mean(plain_error == carl_error) * 100),
                "spatial_error_map_correlation": float(np.corrcoef(carl_error.mean(axis=2).ravel(),
                                                                     plain_error.mean(axis=2).ravel())[0, 1]),
            })
    # Per-band Carl-minus-Plain deltas in the unclipped case.
    band_index = {(r["sample"], r["checkpoint"], r["clipping"], r["band_index_zero_based"]): r
                  for r in band_rows}
    band_comparisons = []
    cloudy_band_rows = []
    band_improvements = []
    for sample in SAMPLES:
        cloudy = all_cloudy[sample].astype(np.float64)
        target = all_targets[sample].astype(np.float64)
        for i, name in enumerate(DSEN2_CR_BAND_ORDER):
            cloudy_diff = cloudy[..., i] - target[..., i]
            cloudy_mae = float(np.abs(cloudy_diff).mean())
            cloudy_band_rows.append({
                "sample": sample, "band_index_zero_based": i, "band_declared_name": name,
                "cloudy_input_mae": cloudy_mae,
                "cloudy_input_bias": float(cloudy_diff.mean()),
                "cloudy_input_prediction_mean_ratio":
                float(cloudy[..., i].mean() / target[..., i].mean())
                if target[..., i].mean() != 0 else float("nan"),
            })
            c, p = band_index[(sample, "carl", "none", i)], band_index[(sample, "plain", "none", i)]
            band_comparisons.append({"sample": sample, "band_index_zero_based": i,
                                     "band_declared_name": name,
                                     "carl_mae": c["mae"], "plain_mae": p["mae"],
                                     "carl_minus_plain_mae": c["mae"] - p["mae"],
                                     "carl_bias": c["signed_bias"], "plain_bias": p["signed_bias"],
                                     "carl_minus_plain_bias": c["signed_bias"] - p["signed_bias"]})
            for checkpoint, row in (("carl", c), ("plain", p)):
                band_improvements.append({
                    "sample": sample, "checkpoint": checkpoint,
                    "band_index_zero_based": i, "band_declared_name": name,
                    "cloudy_input_mae": cloudy_mae, "reconstruction_mae": row["mae"],
                    "mae_improvement_vs_cloudy_percent":
                    float((cloudy_mae - row["mae"]) / cloudy_mae * 100)
                    if cloudy_mae != 0 else float("nan"),
                    "reconstruction_bias": row["signed_bias"],
                    "prediction_to_target_mean_ratio": row["prediction_to_target_mean_ratio"],
                })

    aggregate_rows = []
    for checkpoint in ("carl", "plain", "cloudy_input"):
        for clipping in (("none", "clip_0_10000") if checkpoint != "cloudy_input" else ("none",)):
            source_rows = ([r for r in overall_rows if r["checkpoint"] == checkpoint and r["clipping"] == clipping]
                           if checkpoint != "cloudy_input" else cloudy_rows)
            for metric in ("mae", "rmse", "psnr_db", "mean_signed_bias", "median_absolute_error",
                           "p90_absolute_error", "p95_absolute_error"):
                values = np.asarray([r[metric] for r in source_rows], dtype=np.float64)
                aggregate_rows.append({"checkpoint": checkpoint, "clipping": clipping,
                                       "metric": metric, "sample_count": len(values),
                                       "mean_across_samples": float(np.mean(values)),
                                       "median_across_samples": float(np.median(values)),
                                       "std_across_samples_population": float(np.std(values))})

    _write_csv(OUT / "overall_metrics.csv", overall_rows)
    _write_csv(OUT / "cloudy_input_baseline.csv", cloudy_rows)
    _write_csv(OUT / "per_band_metrics.csv", band_rows)
    _write_csv(OUT / "regional_metrics.csv", regional_rows)
    _write_csv(OUT / "carl_vs_plain.csv", comparisons)
    _write_csv(OUT / "carl_vs_plain_per_band.csv", band_comparisons)
    _write_csv(OUT / "cloudy_input_per_band.csv", cloudy_band_rows)
    _write_csv(OUT / "per_band_improvement.csv", band_improvements)
    _write_csv(OUT / "aggregate_metrics.csv", aggregate_rows)
    _write_csv(OUT / "inference_runtime.csv", runtime_rows)

    visual_scales = {}
    for sample in SAMPLES:
        visual_scales[sample] = _make_visualizations(sample, all_cloudy[sample],
                                                     all_targets[sample], all_outputs[sample])

    manifest = {
        "sample_paths": {name: str(path.relative_to(ROOT)) for name, path in SAMPLES.items()},
        "sample_sha256": {
            name: {
                "cloudy.npy": _sha256(folder / "cloudy.npy"),
                "target.npy": _sha256(folder / "target.npy"),
            }
            for name, folder in SAMPLES.items()
        },
        "checkpoint_paths": {name: str(path.relative_to(ROOT)) for name, path in CHECKPOINTS.items()},
        "checkpoint_sha256": {name: _sha256(path) for name, path in CHECKPOINTS.items()},
        "runtime_versions": {"python": sys.version.split()[0], "numpy": np.__version__,
                             "torch": torch.__version__, "matplotlib": matplotlib.__version__},
        "torch_cpu_threads": threads,
        "normalization": "preprocess_dsen2_cr_optical: clip [0,10000], divide by 2000; output converted back by *2000",
        "evaluation_units": "raw input data units; PSNR peak/data range fixed to 10000",
        "channel_contract": list(DSEN2_CR_BAND_ORDER),
        "channel_identity_caveat": "array labels follow project-declared order and are not independently embedded in the arrays",
        "mask": None,
        "cloud_region_metrics": "unavailable: no trustworthy matched pixel mask",
        "visual_error_scales": visual_scales,
        "prediction_output_paths": [str((prediction_dir / f"{ckpt}_{sample}_unclipped.npy").relative_to(ROOT))
                                    for sample in SAMPLES for ckpt in CHECKPOINTS],
    }
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Diagnostics written under {OUT}")


def main() -> None:
    """Parse the destination and CPU thread count, then run the audit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUT,
                        help="output directory (default: outputs/reconstruction_diagnostics)")
    parser.add_argument("--threads", type=int, default=4, help="PyTorch CPU thread count")
    args = parser.parse_args()
    if args.threads <= 0:
        parser.error("--threads must be positive")
    run(args.out_dir, args.threads)


if __name__ == "__main__":
    main()
