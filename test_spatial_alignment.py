
from pathlib import Path
import numpy as np

folder = Path(
    "data/raw/sen12ms-cr/hf_recovered/spring_scene1_p102"
)

target = np.load(folder / "target.npy").astype(np.float64)

reconstructed = (
    np.load(folder / "reconstructed.npy").astype(np.float64)
    * 2000.0
)

# RGB channels: B04, B03, B02
bands = [3, 2, 1]

target = target[:, :, bands]
reconstructed = reconstructed[:, :, bands]

if target.shape != reconstructed.shape:
    raise ValueError("Target and reconstruction shapes differ")

# Compare only overlapping pixels. No wraparound is allowed.
def shifted_mae(prediction, reference, dy, dx):

    height, width, _ = prediction.shape

    pred_y1 = max(0, -dy)
    pred_y2 = min(height, height - dy)

    pred_x1 = max(0, -dx)
    pred_x2 = min(width, width - dx)

    ref_y1 = pred_y1 + dy
    ref_y2 = pred_y2 + dy

    ref_x1 = pred_x1 + dx
    ref_x2 = pred_x2 + dx

    pred_region = prediction[
        pred_y1:pred_y2,
        pred_x1:pred_x2,
        :
    ]

    ref_region = reference[
        ref_y1:ref_y2,
        ref_x1:ref_x2,
        :
    ]

    return np.mean(np.abs(pred_region - ref_region))


# Original, unshifted comparison
baseline = shifted_mae(reconstructed, target, 0, 0)

results = []

# Test every integer displacement from -5 to +5 pixels.
for dy in range(-5, 6):
    for dx in range(-5, 6):

        mae = shifted_mae(reconstructed, target, dy, dx)

        results.append((mae, dy, dx))

results.sort()

best_mae, best_dy, best_dx = results[0]

print("\nSPATIAL ALIGNMENT TEST — p102")
print("=" * 55)

print(f"Original MAE (0, 0): {baseline:.4f}")
print(f"Best shifted MAE:    {best_mae:.4f}")
print(f"Best target shift:   dy={best_dy}, dx={best_dx}")

improvement = (baseline - best_mae) / baseline * 100

print(f"MAE reduction:       {improvement:.2f}%")

print("\nTOP 10 OFFSETS")
print("-" * 55)

for mae, dy, dx in results[:10]:
    print(
        f"dy={dy:>2}, dx={dx:>2} | "
        f"MAE={mae:.4f}"
    )

print("\nIMPORTANT:")
print("This is a diagnostic comparison, not an image correction.")
print("A better shifted score does not by itself prove misregistration.")

