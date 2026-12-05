from pathlib import Path
import numpy as np

folder = Path("data/raw/sen12ms-cr/sample")

cloudy = np.load(folder / "cloudy.npy").astype(np.float32)
target = np.load(folder / "target.npy").astype(np.float32)
reconstructed = np.load(folder / "reconstructed.npy").astype(np.float32)

# Convert reconstruction back to the original approximate data scale.
reconstructed = reconstructed * 2000

for name, image in [
    ("Cloudy", cloudy),
    ("Target", target),
    ("Reconstructed", reconstructed),
]:
    print(f"\n{name}")
    print("Shape:", image.shape)
    print("Min:", np.min(image))
    print("Max:", np.max(image))
    print("Mean:", np.mean(image))
    print("Std:", np.std(image))
    print("Non-finite values:", np.count_nonzero(~np.isfinite(image)))

print("\nRGB band statistics (B04, B03, B02):")

for index, band_name in zip([3, 2, 1], ["B04", "B03", "B02"]):
    print(f"\n{band_name}")
    for name, image in [
        ("Cloudy", cloudy),
        ("Target", target),
        ("Reconstructed", reconstructed),
    ]:
        band = image[:, :, index]
        print(
            f"{name}: mean={band.mean():.2f}, "
            f"min={band.min():.2f}, max={band.max():.2f}"
        )