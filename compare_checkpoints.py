
from pathlib import Path
import csv

import numpy as np
import torch

from src.models.dsen2_cr import (
    DSen2CR,
    load_dsen2_cr_hdf5_weights,
)

from src.preprocessing.dsen2_cr_input import (
    DSEN2_CR_BAND_ORDER,
    preprocess_dsen2_cr_optical,
)


# --------------------------------------------------
# 1. Paths and configuration
# --------------------------------------------------

SAMPLE_DIR = Path(
    "data/raw/sen12ms-cr/hf_recovered/spring_scene1_p102"
)

OUTPUT_DIR = Path("outputs/checkpoint_comparison/p102")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINTS = {
    "carl": Path("checkpoints/model_noSARcarl.hdf5"),
    "plain": Path("checkpoints/model_noSARplain.hdf5"),
}

BAND_NAMES = list(DSEN2_CR_BAND_ORDER)
PEAK_VALUE = 10000.0

device = torch.device("cpu")


# --------------------------------------------------
# 2. Load the same input and target for both models
# --------------------------------------------------

cloudy = np.load(SAMPLE_DIR / "cloudy.npy").astype(np.float64)
target = np.load(SAMPLE_DIR / "target.npy").astype(np.float64)

expected_shape = (256, 256, 13)

if cloudy.shape != expected_shape or target.shape != expected_shape:
    raise ValueError(
        f"Unexpected shapes: cloudy={cloudy.shape}, "
        f"target={target.shape}"
    )

preprocessed = preprocess_dsen2_cr_optical(
    cloudy.astype(np.float32),
    channel_axis=-1,
    band_names=DSEN2_CR_BAND_ORDER,
)

input_tensor = torch.from_numpy(
    np.ascontiguousarray(preprocessed)
).unsqueeze(0).to(device)

print("Input shape:", input_tensor.shape)
print("Input range:", input_tensor.min().item(),
      input_tensor.max().item())


# --------------------------------------------------
# 3. Metric calculation
# --------------------------------------------------

def calculate_metrics(prediction, reference):
    error = prediction - reference

    mae = np.mean(np.abs(error))
    rmse = np.sqrt(np.mean(error ** 2))
    bias = np.mean(error)

    psnr = (
        float("inf")
        if rmse == 0
        else 20 * np.log10(PEAK_VALUE / rmse)
    )

    return mae, rmse, psnr, bias


# Cloudy baseline metrics
cloudy_mae, cloudy_rmse, cloudy_psnr, _ = (
    calculate_metrics(cloudy, target)
)

print("\nCLOUDY INPUT BASELINE")
print(f"MAE:  {cloudy_mae:.4f}")
print(f"RMSE: {cloudy_rmse:.4f}")
print(f"PSNR: {cloudy_psnr:.4f} dB")


# --------------------------------------------------
# 4. Load and evaluate both checkpoints
# --------------------------------------------------

all_results = []

for checkpoint_name, checkpoint_path in CHECKPOINTS.items():

    print("\n" + "=" * 70)
    print("CHECKPOINT:", checkpoint_name.upper())
    print("=" * 70)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    model = DSen2CR().to(device)

    load_dsen2_cr_hdf5_weights(
        model,
        checkpoint_path,
    )

    model.eval()

    with torch.inference_mode():
        prediction = model(input_tensor)

    prediction = (
        prediction.squeeze(0)
        .cpu()
        .numpy()
    )

    prediction = np.transpose(prediction, (1, 2, 0))

    if prediction.shape != expected_shape:
        raise ValueError(
            f"Unexpected prediction shape: {prediction.shape}"
        )

    if not np.isfinite(prediction).all():
        raise ValueError("Prediction contains NaN or infinity")

    # Convert normalized output into original data units.
    prediction_raw = prediction.astype(np.float64) * 2000.0

    # Save separately. Never overwrite the original baseline.
    output_path = OUTPUT_DIR / f"reconstructed_{checkpoint_name}.npy"
    np.save(output_path, prediction_raw.astype(np.float32))

    print("Saved:", output_path)
    print("Prediction range:",
          prediction_raw.min(), prediction_raw.max())

    overall_mae, overall_rmse, overall_psnr, overall_bias = (
        calculate_metrics(prediction_raw, target)
    )

    improvement = (
        (cloudy_mae - overall_mae) / cloudy_mae * 100
    )

    print("\nOVERALL 13-BAND RESULTS")
    print(f"MAE:         {overall_mae:.4f}")
    print(f"RMSE:        {overall_rmse:.4f}")
    print(f"PSNR:        {overall_psnr:.4f} dB")
    print(f"Bias:        {overall_bias:.4f}")
    print(f"MAE improvement: {improvement:.2f}%")

    for index, band_name in enumerate(BAND_NAMES):

        mae, rmse, psnr, bias = calculate_metrics(
            prediction_raw[:, :, index],
            target[:, :, index],
        )

        cloudy_band_mae = calculate_metrics(
            cloudy[:, :, index],
            target[:, :, index],
        )[0]

        band_improvement = (
            (cloudy_band_mae - mae) / cloudy_band_mae * 100
            if cloudy_band_mae != 0 else float("nan")
        )

        all_results.append({
            "checkpoint": checkpoint_name,
            "band": band_name,
            "cloudy_mae": cloudy_band_mae,
            "reconstruction_mae": mae,
            "improvement_percent": band_improvement,
            "rmse": rmse,
            "psnr": psnr,
            "bias": bias,
        })

        print(
            f"{band_name:<5} | "
            f"MAE: {mae:9.2f} | "
            f"Improvement: {band_improvement:8.2f}% | "
            f"RMSE: {rmse:9.2f} | "
            f"PSNR: {psnr:7.2f} | "
            f"Bias: {bias:9.2f}"
        )

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# --------------------------------------------------
# 5. Save detailed comparison CSV
# --------------------------------------------------

csv_path = OUTPUT_DIR / "checkpoint_band_comparison.csv"

with open(csv_path, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=all_results[0].keys(),
    )
    writer.writeheader()
    writer.writerows(all_results)

print("\nDetailed results saved:", csv_path)


# --------------------------------------------------
# 6. Final checkpoint comparison
# --------------------------------------------------

print("\n" + "=" * 70)
print("CHECKPOINT COMPARISON COMPLETED")
print("=" * 70)

print("Carl prediction: ", OUTPUT_DIR / "reconstructed_carl.npy")
print("Plain prediction:", OUTPUT_DIR / "reconstructed_plain.npy")
print("Band metrics:    ", csv_path)
print("\nBoth predictions were evaluated against the same p102 target.")
