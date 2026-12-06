
from pathlib import Path
import csv
import numpy as np

# --------------------------------------------------
# 1. Sample locations
# --------------------------------------------------

SAMPLES = {
    "spring_scene1_p100": Path("data/raw/sen12ms-cr/sample"),
    "spring_scene1_p101": Path(
        "data/raw/sen12ms-cr/hf_recovered/spring_scene1_p101"
    ),
    "spring_scene1_p102": Path(
        "data/raw/sen12ms-cr/hf_recovered/spring_scene1_p102"
    ),
}

BAND_NAMES = [
    "B01", "B02", "B03", "B04", "B05",
    "B06", "B07", "B08", "B8A", "B09",
    "B10", "B11", "B12",
]

PEAK_VALUE = 10000.0
OUTPUT_DIR = Path("outputs/per_band_evaluation")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

all_results = []

# --------------------------------------------------
# 2. Metric calculation
# --------------------------------------------------

def calculate_metrics(prediction, target):
    error = prediction - target

    mae = np.mean(np.abs(error))
    rmse = np.sqrt(np.mean(error ** 2))
    bias = np.mean(error)

    psnr = (
        float("inf")
        if rmse == 0
        else 20 * np.log10(PEAK_VALUE / rmse)
    )

    return mae, rmse, psnr, bias


# --------------------------------------------------
# 3. Evaluate each sample and each band
# --------------------------------------------------

for sample_name, folder in SAMPLES.items():

    cloudy = np.load(folder / "cloudy.npy").astype(np.float64)
    target = np.load(folder / "target.npy").astype(np.float64)

    reconstructed = np.load(
        folder / "reconstructed.npy"
    ).astype(np.float64)

    # Convert model output from normalized units
    # back to the original Sentinel-2 data scale.
    reconstructed *= 2000.0

    expected_shape = (256, 256, 13)

    if cloudy.shape != expected_shape:
        raise ValueError(f"{sample_name}: unexpected cloudy shape {cloudy.shape}")

    if target.shape != expected_shape:
        raise ValueError(f"{sample_name}: unexpected target shape {target.shape}")

    if reconstructed.shape != expected_shape:
        raise ValueError(
            f"{sample_name}: unexpected reconstruction shape "
            f"{reconstructed.shape}"
        )

    print(f"\n{'=' * 75}")
    print(f"SAMPLE: {sample_name}")
    print(f"{'=' * 75}")

    print(
        f"{'Band':<8}"
        f"{'Cloudy MAE':>13}"
        f"{'Recon MAE':>13}"
        f"{'Improvement':>14}"
        f"{'Recon RMSE':>13}"
        f"{'Recon PSNR':>13}"
        f"{'Bias':>12}"
    )

    for index, band_name in enumerate(BAND_NAMES):

        cloudy_band = cloudy[:, :, index]
        target_band = target[:, :, index]
        reconstructed_band = reconstructed[:, :, index]

        cloudy_mae, _, _, _ = calculate_metrics(
            cloudy_band, target_band
        )

        recon_mae, recon_rmse, recon_psnr, bias = (
            calculate_metrics(reconstructed_band, target_band)
        )

        improvement = (
            (cloudy_mae - recon_mae) / cloudy_mae * 100
            if cloudy_mae != 0 else float("nan")
        )

        print(
            f"{band_name:<8}"
            f"{cloudy_mae:>13.2f}"
            f"{recon_mae:>13.2f}"
            f"{improvement:>13.2f}%"
            f"{recon_rmse:>13.2f}"
            f"{recon_psnr:>13.2f}"
            f"{bias:>12.2f}"
        )

        all_results.append({
            "sample": sample_name,
            "band": band_name,
            "cloudy_mae": cloudy_mae,
            "reconstructed_mae": recon_mae,
            "mae_improvement_percent": improvement,
            "reconstructed_rmse": recon_rmse,
            "reconstructed_psnr": recon_psnr,
            "reconstruction_bias": bias,
        })


# --------------------------------------------------
# 4. Save detailed results to CSV
# --------------------------------------------------

csv_path = OUTPUT_DIR / "per_band_metrics.csv"

with open(csv_path, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=all_results[0].keys()
    )
    writer.writeheader()
    writer.writerows(all_results)

print(f"\nDetailed per-band results saved to: {csv_path}")


# --------------------------------------------------
# 5. Average improvement for each band
# --------------------------------------------------

print("\nAVERAGE MAE IMPROVEMENT ACROSS THREE SAMPLES")
print("-" * 45)

for band_name in BAND_NAMES:

    values = [
        result["mae_improvement_percent"]
        for result in all_results
        if result["band"] == band_name
    ]

    print(f"{band_name:<8}: {np.mean(values):.2f}%")
