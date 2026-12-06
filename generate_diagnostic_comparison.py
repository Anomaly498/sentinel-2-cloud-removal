
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

folder = Path(
    "data/raw/sen12ms-cr/hf_recovered/spring_scene1_p102"
)

cloudy = np.load(folder / "cloudy.npy").astype(np.float32)
target = np.load(folder / "target.npy").astype(np.float32)

reconstructed = (
    np.load(folder / "reconstructed.npy").astype(np.float32) * 2000
)

bands = [3, 2, 1]

def make_rgb(image):
    rgb = image[:, :, bands].copy()
    output = []

    for channel in range(3):
        values = rgb[:, :, channel]

        low, high = np.percentile(values, [2, 98])

        stretched = (values - low) / (high - low + 1e-8)
        output.append(np.clip(stretched, 0, 1))

    return np.stack(output, axis=-1)


images = [
    ("Cloudy input", cloudy),
    ("Reconstruction", reconstructed),
    ("Cloud-free target", target),
]

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for ax, (title, image) in zip(axes, images):
    ax.imshow(make_rgb(image))
    ax.set_title(title + " (independent stretch)")
    ax.axis("off")

fig.suptitle("p102 — Diagnostic contrast comparison")

fig.tight_layout()

output = Path("outputs/comparison_figures/p102_diagnostic.png")
output.parent.mkdir(parents=True, exist_ok=True)

fig.savefig(output, dpi=200, bbox_inches="tight")
plt.close(fig)

print(f"Saved diagnostic comparison: {output}")
