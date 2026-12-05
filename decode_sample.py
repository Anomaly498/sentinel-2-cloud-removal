import numpy as np
from pathlib import Path

folder = Path("data/raw/sen12ms-cr/sample")

# Decode optical arrays as documented int16
cloudy = np.fromfile(folder / "cloudy.bin", dtype="<i2")
target = np.fromfile(folder / "target.bin", dtype="<i2")

# Decode SAR as float32
sar = np.fromfile(folder / "sar.bin", dtype="<f4")

cloudy = cloudy.reshape(256, 256, 13)
target = target.reshape(256, 256, 13)
sar = sar.reshape(256, 256, 2)

np.save(folder / "cloudy.npy", cloudy)
np.save(folder / "target.npy", target)
np.save(folder / "sar.npy", sar)

for name, array in [
    ("Cloudy", cloudy),
    ("Target", target),
    ("SAR", sar),
]:
    print(f"\n{name}")
    print("Shape:", array.shape)
    print("Dtype:", array.dtype)
    print("Min:", array.min())
    print("Max:", array.max())
    print("Finite:", np.isfinite(array).all())

print("\nArrays decoded successfully.")
