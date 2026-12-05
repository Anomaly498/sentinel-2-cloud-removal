import numpy as np
from pathlib import Path

folder = Path("data/raw/sen12ms-cr/sample")

# Optical data: test as little-endian unsigned 16-bit
cloudy = np.fromfile(folder / "cloudy.bin", dtype="<u2")
target = np.fromfile(folder / "target.bin", dtype="<u2")

# SAR data: little-endian float32
sar = np.fromfile(folder / "sar.bin", dtype="<f4")

cloudy = cloudy.reshape(256, 256, 13)
target = target.reshape(256, 256, 13)
sar = sar.reshape(256, 256, 2)

for name, array in [
    ("Cloudy", cloudy),
    ("Target", target),
    ("SAR", sar),
]:
    print(f"\n{name}")
    print("Shape:", array.shape)
    print("Dtype:", array.dtype)
    print("Finite:", np.isfinite(array).all())

    for band in range(array.shape[-1]):
        values = array[:, :, band]
        print(
            f"Band {band + 1:02d}:",
            f"min={values.min():.4f}",
            f"max={values.max():.4f}",
            f"mean={values.mean():.4f}"
        )

np.save(folder / "cloudy.npy", cloudy)
np.save(folder / "target.npy", target)
np.save(folder / "sar.npy", sar)

print("\nSaved reshaped arrays successfully.")
