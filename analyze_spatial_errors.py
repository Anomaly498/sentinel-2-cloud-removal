
from pathlib import Path
import csv

import numpy as np
import matplotlib.pyplot as plt

# --------------------------------------------------
# 1. Load p102
# --------------------------------------------------

folder = Path(
    "data/raw/sen12ms-cr/hf_recovered/spring_scene1_p102"
)

output_dir = Path("outputs/spatial_analysis/p102")
output_dir.mkdir(parents=True, exist_ok=True)

target = np.load(folder / "target.npy").astype(np.float64)

reconstructed = (
    np.load(folder / "reconstructed.npy").astype(np.float64)
    * 2000.0
)

if target.shape != reconstructed.shape:
    raise ValueError("Target and reconstruction shapes do not match")

if not np.isfinite(target).all() or not np.isfinite(reconstructed).all():
    raise ValueError("Non-finite pixel values found")

# RGB band indices: B04, B03, B02
rgb_indices = [3, 2, 1]
rgb_names = ["B04", "B03", "B02"]

# --------------------------------------------------
# 2. Calculate pixel-level errors
# --------------------------------------------------

rgb_target = target[:, :, rgb_indices]
rgb_recon = reconstructed[:, :, rgb_indices]

signed_error = rgb_recon - rgb_target
absolute_error = np.abs(signed_error)

# Mean absolute error across RGB bands for each pixel
pixel_error = np.mean(absolute_error, axis=2)

print("\nPIXEL-LEVEL RGB ERROR")
print("=" * 55)
print("Mean absolute error:", pixel_error.mean())
print("Median absolute error:", np.median(pixel_error))
print("90th percentile:", np.percentile(pixel_error, 90))
print("95th percentile:", np.percentile(pixel_error, 95))
print("Maximum:", pixel_error.max())

# --------------------------------------------------
# 3. Shared visualization stretch for target/reconstruction
# --------------------------------------------------

limits = []

for channel in range(3):
    combined = np.concatenate([
        rgb_target[:, :, channel].ravel(),
        rgb_recon[:, :, channel].ravel()
    ])

    low, high = np.percentile(combined, [2, 98])

    if high <= low:
        high = low + 1

    limits.append((low, high))


def make_rgb(image):
    channels = []

    for channel, (low, high) in enumerate(limits):
        values = image[:, :, channel]
        stretched = (values - low) / (high - low)
        channels.append(np.clip(stretched, 0, 1))

    return np.stack(channels, axis=-1)


target_rgb = make_rgb(rgb_target)
recon_rgb = make_rgb(rgb_recon)

# --------------------------------------------------
# 4. Create spatial error visualization
# --------------------------------------------------

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

axes[0].imshow(target_rgb)
axes[0].set_title("Cloud-free target")

axes[1].imshow(recon_rgb)
axes[1].set_title("Reconstruction (shared stretch)")

im = axes[2].imshow(pixel_error, cmap="inferno")
axes[2].set_title("Mean absolute RGB error")

fig.colorbar(im, ax=axes[2], label="Absolute error (original units)")

for ax in axes:
    ax.axis("off")

fig.suptitle("p102 — Spatial reconstruction error")

fig.tight_layout()

fig.savefig(
    output_dir / "spatial_error_map.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)

# --------------------------------------------------
# 5. Per-band signed and absolute error statistics
# --------------------------------------------------

print("\nPER-BAND SPATIAL ERROR")
print("=" * 55)

for index, band_name in zip(rgb_indices, rgb_names):

    error = reconstructed[:, :, index] - target[:, :, index]

    print(f"\n{band_name}")
    print("Mean signed error:", error.mean())
    print("Mean absolute error:", np.abs(error).mean())
    print("RMSE:", np.sqrt(np.mean(error ** 2)))

# --------------------------------------------------
# 6. Divide image into a 4 x 4 grid
# --------------------------------------------------

height, width = target.shape[:2]

grid_rows = 4
grid_cols = 4

results = []

print("\nREGIONAL RGB ERROR — 4 x 4 GRID")
print("=" * 65)

for row in range(grid_rows):
    for col in range(grid_cols):

        y1 = row * height // grid_rows
        y2 = (row + 1) * height // grid_rows

        x1 = col * width // grid_cols
        x2 = (col + 1) * width // grid_cols

        region_error = pixel_error[y1:y2, x1:x2]

        mae = region_error.mean()
        rmse = np.sqrt(np.mean(region_error ** 2))

        results.append({
            "grid_row": row + 1,
            "grid_column": col + 1,
            "row_start": y1,
            "row_end": y2,
            "col_start": x1,
            "col_end": x2,
            "rgb_mae": mae,
            "rgb_error_rmse": rmse,
        })

        print(
            f"Region ({row + 1},{col + 1}) | "
            f"MAE: {mae:.2f} | "
            f"RMSE: {rmse:.2f}"
        )

# Save regional statistics

csv_path = output_dir / "regional_errors.csv"

with open(csv_path, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )
    writer.writeheader()
    writer.writerows(results)

print("\nSaved spatial error map:")
print(output_dir / "spatial_error_map.png")

print("\nSaved regional error data:")
print(csv_path)
