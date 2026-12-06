
from pathlib import Path
import numpy as np

ROOT = Path("data/raw/sen12ms-cr/hf_recovered")
SAMPLES = {
    "spring_scene1_p100": Path("data/raw/sen12ms-cr/sample"),
    "spring_scene1_p101": Path("data/raw/sen12ms-cr/hf_recovered/spring_scene1_p101"),
    "spring_scene1_p102": Path("data/raw/sen12ms-cr/hf_recovered/spring_scene1_p102"),
}
SCALE = 2000.0
PEAK_VALUE = 10000.0


def calculate_metrics(prediction, target):
    prediction = prediction.astype(np.float64)
    target = target.astype(np.float64)

    mae = np.mean(np.abs(prediction - target))
    rmse = np.sqrt(np.mean((prediction - target) ** 2))

    psnr = (
        float("inf")
        if rmse == 0
        else 20 * np.log10(PEAK_VALUE / rmse)
    )

    return mae, rmse, psnr


for sample_name, folder in SAMPLES.items():
    cloudy = np.load(folder / "cloudy.npy").astype(np.float64)
    target = np.load(folder / "target.npy").astype(np.float64)
    reconstructed = np.load(folder / "reconstructed.npy").astype(np.float64)

    # Model output is normalized. Convert back to original data units.
    reconstructed *= SCALE

    cloudy_metrics = calculate_metrics(cloudy, target)
    reconstructed_metrics = calculate_metrics(reconstructed, target)

    cloudy_mae, cloudy_rmse, cloudy_psnr = cloudy_metrics
    recon_mae, recon_rmse, recon_psnr = reconstructed_metrics

    mae_improvement = (
        (cloudy_mae - recon_mae) / cloudy_mae
    ) * 100

    print(f"\n{'=' * 55}")
    print(f"SAMPLE: {sample_name}")
    print(f"{'=' * 55}")

    print("\nCloudy input:")
    print(f"MAE:  {cloudy_mae:.4f}")
    print(f"RMSE: {cloudy_rmse:.4f}")
    print(f"PSNR: {cloudy_psnr:.4f} dB")

    print("\nReconstructed output:")
    print(f"MAE:  {recon_mae:.4f}")
    print(f"RMSE: {recon_rmse:.4f}")
    print(f"PSNR: {recon_psnr:.4f} dB")

    print(f"\nMAE improvement: {mae_improvement:.2f}%")
