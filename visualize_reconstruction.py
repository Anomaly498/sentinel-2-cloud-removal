from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
SAMPLE_DIR = ROOT / "data" / "raw" / "sen12ms-cr" / "sample"

cloudy = np.load(SAMPLE_DIR / "cloudy.npy").astype(np.float32)
target = np.load(SAMPLE_DIR / "target.npy").astype(np.float32)
reconstructed = np.load(SAMPLE_DIR / "reconstructed.npy").astype(np.float32)


def make_rgb(image):
    # RGB: B04, B03, B02
    rgb = image[:, :, [3, 2, 1]]

    # Independent percentile stretch for display only.
    low = np.percentile(rgb, 2, axis=(0, 1))
    high = np.percentile(rgb, 98, axis=(0, 1))

    rgb = (rgb - low) / (high - low + 1e-8)
    return np.clip(rgb, 0, 1)


fig, axes = plt.subplots(1, 3, figsize=(16, 6))

images = [
    ("Cloudy Input", cloudy),
    ("DSen2-CR Reconstruction", reconstructed * 2000),
    ("Cloud-Free Target", target),
]

for ax, (title, image) in zip(axes, images):
    ax.imshow(make_rgb(image))
    ax.set_title(title)
    ax.axis("off")

plt.tight_layout()
plt.savefig(SAMPLE_DIR / "reconstruction_comparison.png", dpi=150)
plt.close()

print("Comparison saved successfully.")