import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

folder = Path("data/raw/sen12ms-cr/sample")

cloudy = np.load(folder / "cloudy.npy")
target = np.load(folder / "target.npy")

def make_rgb(image):
    # Sentinel-2 RGB: B04, B03, B02
    rgb = image[:, :, [3, 2, 1]].astype(np.float32)

    # Percentile stretch for visualization only
    low = np.percentile(rgb, 2)
    high = np.percentile(rgb, 98)

    rgb = (rgb - low) / (high - low + 1e-8)
    return np.clip(rgb, 0, 1)

fig, axes = plt.subplots(1, 2, figsize=(12, 6))

axes[0].imshow(make_rgb(cloudy))
axes[0].set_title("Cloudy Sentinel-2")
axes[0].axis("off")

axes[1].imshow(make_rgb(target))
axes[1].set_title("Cloud-free reference")
axes[1].axis("off")

plt.tight_layout()

output = folder / "sample_comparison.png"
plt.savefig(output, dpi=150, bbox_inches="tight")
plt.close()

print(f"Saved preview to: {output}")
