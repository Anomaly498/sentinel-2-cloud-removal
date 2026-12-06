
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


SAMPLE_DIR = Path("data/raw/sen12ms-cr/hf_recovered/spring_scene1_p102")
OUTPUT_DIR = Path("outputs/checkpoint_comparison/p102")

# Sentinel-2 true-colour bands, using zero-based channel indices.
RGB_INDICES = [3, 2, 1]  # B04, B03, B02


def load_array(filename):
    path = SAMPLE_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    return np.load(path).astype(np.float32)


def make_rgb(image):
    if image.ndim != 3 or image.shape[-1] != 13:
        raise ValueError(f"Expected HWC image with 13 bands, got {image.shape}")
    return image[:, :, RGB_INDICES]


def main():
    cloudy = load_array("cloudy.npy")
    target = load_array("target.npy")

    # These predictions are ALREADY in raw reflectance units.
    carl = np.load(OUTPUT_DIR / "reconstructed_carl.npy").astype(np.float32)
    plain = np.load(OUTPUT_DIR / "reconstructed_plain.npy").astype(np.float32)

    images = {
        "Cloudy input": cloudy,
        "Cloud-free target": target,
        "Carl reconstruction": carl,
        "Plain reconstruction": plain,
    }

    for name, image in images.items():
        if image.shape != target.shape:
            raise ValueError(
                f"{name} shape {image.shape} does not match target {target.shape}"
            )

    rgb_images = {name: make_rgb(image) for name, image in images.items()}

    # Calculate one fixed display range per RGB channel from the target.
    # Apply these same limits to every panel.
    target_rgb = rgb_images["Cloud-free target"]
    lower = np.percentile(target_rgb, 2, axis=(0, 1))
    upper = np.percentile(target_rgb, 98, axis=(0, 1))

    def display_stretch(rgb):
        stretched = (rgb - lower) / (upper - lower + 1e-8)
        return np.clip(stretched, 0, 1)

    fig, axes = plt.subplots(1, 4, figsize=(19, 5))

    for axis, (name, rgb) in zip(axes, rgb_images.items()):
        axis.imshow(display_stretch(rgb))
        axis.set_title(name, fontsize=11)
        axis.axis("off")

    fig.suptitle(
        "p102 — Cloud Removal Checkpoint Comparison\n"
        "B04/B03/B02 | Shared target-based display stretch",
        fontsize=14,
    )
    plt.tight_layout()

    output_path = OUTPUT_DIR / "checkpoint_visual_comparison.png"
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.show()

    print(f"Saved comparison: {output_path}")
    print(f"Shared RGB lower limits: {lower}")
    print(f"Shared RGB upper limits: {upper}")


if __name__ == "__main__":
    main()
