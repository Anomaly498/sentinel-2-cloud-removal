import sys
import numpy as np
import torch
from pathlib import Path

from src.models.dsen2_cr import (
    DSen2CR,
    load_dsen2_cr_hdf5_weights,
)
from src.preprocessing.dsen2_cr_input import (
    DSEN2_CR_BAND_ORDER,
    preprocess_dsen2_cr_optical,
)

# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

sample_dir = Path(
    sys.argv[1] if len(sys.argv) > 1
    else "data/raw/sen12ms-cr/sample"
)
checkpoint = Path("checkpoints/model_noSARcarl.hdf5")

# --------------------------------------------------
# 2. Load cloudy Sentinel-2 image
# --------------------------------------------------

cloudy = np.load(sample_dir / "cloudy.npy")

print("Original image shape:", cloudy.shape)
print("Original data type:", cloudy.dtype)

# --------------------------------------------------
# 3. Apply the checkpoint-specific optical preprocessing
# --------------------------------------------------

cloudy = preprocess_dsen2_cr_optical(
    cloudy,
    channel_axis=-1,
    # NumPy arrays do not carry band labels. This declares the expected
    # SEN12MS-CR sequence; confirm provenance when preparing other inputs.
    band_names=DSEN2_CR_BAND_ORDER,
)

# --------------------------------------------------
# 5. Add batch dimension
# --------------------------------------------------

input_tensor = torch.from_numpy(
    np.ascontiguousarray(cloudy)
).unsqueeze(0)

print("Model input shape:", input_tensor.shape)
print("Input range:", input_tensor.min().item(),
      input_tensor.max().item())

# --------------------------------------------------
# 6. Initialize model and load checkpoint
# --------------------------------------------------

device = torch.device("cpu")

model = DSen2CR().to(device)

load_dsen2_cr_hdf5_weights(
    model,
    checkpoint
)

model.eval()

# --------------------------------------------------
# 7. Perform reconstruction
# --------------------------------------------------

input_tensor = input_tensor.to(device)

with torch.inference_mode():
    reconstructed = model(input_tensor)

print("Output shape:", reconstructed.shape)
print("Output range:",
      reconstructed.min().item(),
      reconstructed.max().item())

# --------------------------------------------------
# 8. Save reconstruction
# --------------------------------------------------

output = reconstructed.squeeze(0).cpu().numpy()

output = np.transpose(output, (1, 2, 0))

np.save(sample_dir / "reconstructed.npy", output)

print("\nReconstruction saved successfully.")
