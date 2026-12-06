
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

# --------------------------------------------------
# 1. Locate the three experimental samples
# --------------------------------------------------

SAMPLES = {
    "p100": Path("data/raw/sen12ms-cr/sample"),
    "p101": Path(
        "data/raw/sen12ms-cr/hf_recovered/spring_scene1_p101"
    ),
    "p102": Path(
        "data/raw/sen12ms-cr/hf_recovered/spring_scene1_p102"
    ),
}

OUTPUT_DIR = Path("outputs/comparison_figures")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# RGB display: B04, B03, B02
RGB_BANDS = [3, 2, 1]

sample_data = {}


# --------------------------------------------------
# 2. Load actual experimental data
# --------------------------------------------------

for name, folder in SAMPLES.items():

    cloudy = np.load(folder / "cloudy.npy").astype(np.float32)
    target = np.load(folder / "target.npy").astype(np.float32)

    reconstructed = np.load(
        folder / "reconstructed.npy"
    ).astype(np.float32)

    # Model output is normalized by 2000.
    # Convert it back to the original data scale.
    reconstructed *= 2000.0

    expected_shape = (256, 256, 13)

    for label, array in [
        ("cloudy", cloudy),
        ("target", target),
        ("reconstructed", reconstructed),
    ]:
        if array.shape != expected_shape:
            raise ValueError(
                f"{name}: {label} has unexpected shape {array.shape}"
            )

        if not np.isfinite(array).all():
            raise ValueError(
                f"{name}: {label} contains NaN or infinite values"
            )

    sample_data[name] = {
        "cloudy": cloudy,
        "reconstructed": reconstructed,
        "target": target,
    }

print("All three samples loaded and validated.")


# --------------------------------------------------
# 3. Create a common RGB display stretch
# --------------------------------------------------

def calculate_shared_limits(images):
    limits = []

    for band in RGB_BANDS:
        values = np.concatenate([
            image[:, :, band].ravel()
            for image in images
        ])

        low, high = np.percentile(values, [2, 98])

        if high <= low:
            high = low + 1.0

        limits.append((low, high))

    return limits


def make_rgb(image, limits):
    channels = []

    for band, (low, high) in zip(RGB_BANDS, limits):
        channel = image[:, :, band]

        stretched = (channel - low) / (high - low)
        stretched = np.clip(stretched, 0, 1)

        channels.append(stretched)

    return np.stack(channels, axis=-1)


# --------------------------------------------------
# 4. Generate one comparison for each sample
# --------------------------------------------------

panel_names = [
    ("cloudy", "Cloudy input"),
    ("reconstructed", "DSen2-CR reconstruction"),
    ("target", "Cloud-free target"),
]

for sample_name, data in sample_data.items():

    limits = calculate_shared_limits([
        data["cloudy"],
        data["reconstructed"],
        data["target"],
    ])

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for ax, (key, title) in zip(axes, panel_names):

        rgb = make_rgb(data[key], limits)

        ax.imshow(rgb)
        ax.set_title(title, fontsize=12)
        ax.axis("off")

    fig.suptitle(
        f"Sentinel-2 Cloud Reconstruction — {sample_name}",
        fontsize=15
    )

    fig.text(
        0.5,
        0.025,
        "RGB display: B04 / B03 / B02 | "
        "Shared 2nd–98th percentile stretch within this sample",
        ha="center",
        fontsize=9
    )

    fig.tight_layout(rect=[0, 0.06, 1, 0.92])

    output_path = OUTPUT_DIR / f"{sample_name}_comparison.png"

    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {output_path}")


# --------------------------------------------------
# 5. Generate a combined 3-sample comparison
# --------------------------------------------------

fig, axes = plt.subplots(3, 3, figsize=(14, 14))

for row, (sample_name, data) in enumerate(sample_data.items()):

    limits = calculate_shared_limits([
        data["cloudy"],
        data["reconstructed"],
        data["target"],
    ])

    for col, (key, title) in enumerate(panel_names):

        rgb = make_rgb(data[key], limits)

        axes[row, col].imshow(rgb)
        axes[row, col].axis("off")

        if row == 0:
            axes[row, col].set_title(title, fontsize=12)

        if col == 0:
            axes[row, col].set_ylabel(
                sample_name,
                fontsize=12
            )

fig.suptitle(
    "DSen2-CR: Three-Sample Preliminary Comparison",
    fontsize=16
)

fig.tight_layout(rect=[0, 0, 1, 0.96])

combined_path = OUTPUT_DIR / "all_samples_comparison.png"

fig.savefig(combined_path, dpi=200, bbox_inches="tight")
plt.close(fig)

print(f"\nCombined comparison saved: {combined_path}")
print("\nAll comparison images generated successfully.")
