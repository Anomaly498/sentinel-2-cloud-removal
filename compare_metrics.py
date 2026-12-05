from pathlib import Path
import numpy as np

folder = Path("data/raw/sen12ms-cr/sample")

cloudy = np.load(folder / "cloudy.npy").astype(np.float32)
target = np.load(folder / "target.npy").astype(np.float32)
reconstructed = (
    np.load(folder / "reconstructed.npy").astype(np.float32) * 2000
)


def calculate_metrics(prediction, reference):
    difference = prediction - reference

    mae = np.mean(np.abs(difference))
    rmse = np.sqrt(np.mean(difference ** 2))

    # Use the same fixed data range for both comparisons.
    data_range = 10000.0
    mse = np.mean(difference ** 2)

    if mse == 0:
        psnr = float("inf")
    else:
        psnr = 20 * np.log10(data_range / rmse)

    return mae, rmse, psnr


for name, prediction in [
    ("Cloudy Input", cloudy),
    ("DSen2-CR Reconstruction", reconstructed),
]:
    mae, rmse, psnr = calculate_metrics(prediction, target)

    print(f"\n{name} vs Cloud-Free Target")
    print(f"MAE:  {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"PSNR: {psnr:.4f} dB")