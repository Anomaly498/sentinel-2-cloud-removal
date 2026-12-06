
from pathlib import Path
import numpy as np

folder = Path(
    "data/raw/sen12ms-cr/hf_recovered/spring_scene1_p102"
)

cloudy = np.load(folder / "cloudy.npy").astype(np.float64)
target = np.load(folder / "target.npy").astype(np.float64)
reconstructed = (
    np.load(folder / "reconstructed.npy").astype(np.float64) * 2000
)

# RGB bands: B04, B03, B02
bands = [3, 2, 1]

for name, image in [
    ("CLOUDY", cloudy),
    ("RECONSTRUCTED", reconstructed),
    ("CLOUD-FREE TARGET", target),
]:

    rgb = image[:, :, bands]

    print("\n" + "=" * 55)
    print(name)
    print("=" * 55)

    print("Minimum:", rgb.min())
    print("Maximum:", rgb.max())
    print("Mean:", rgb.mean())
    print("Median:", np.median(rgb))
    print("Percentiles:", np.percentile(
        rgb, [1, 2, 5, 25, 50, 75, 95, 98, 99]
    ))

    print("Exactly zero pixels:", np.sum(rgb == 0))
    print("Negative values:", np.sum(rgb < 0))
    print("Pixels below 100:", np.sum(rgb < 100))
