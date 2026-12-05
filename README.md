# Generative AI-Based Cloud Removal and Reconstruction for Sentinel-2

Beginner-friendly starter structure for a research project on cloud removal and reconstruction in Sentinel-2 satellite imagery. The initial dataset candidate is **SEN12MS-CR**. This scaffold does not download data, train a model, or implement a GAN or U-Net.

The project is organized so preprocessing, evaluation, and inference can be developed independently. A separately trained model can later be connected through `src/models/` and used from `src/inference/` without coupling it to dataset preparation.

## Project layout

| Path | Purpose |
| --- | --- |
| `src/data/` | Dataset reading, metadata, and sample definitions. Keep dataset-specific details here. |
| `src/preprocessing/` | Reusable steps to inspect, normalize, tile, or prepare imagery. |
| `src/evaluation/` | Image quality metrics and evaluation routines for reconstructed imagery. |
| `src/inference/` | Loading a trained model and running it on prepared imagery. |
| `src/models/` | Model interface and adapters for separately trained models; currently includes only a temporary dummy for pipeline checks. |
| `src/utils/` | Small shared helpers, configuration, and logging utilities. |
| `scripts/` | Command-line entry points for repeatable project tasks. |
| `tests/` | Automated checks for project modules, including the reconstruction interface contract. |
| `data/raw/` | Original downloaded data, kept unchanged. No data is included. |
| `data/processed/` | Prepared or converted data derived from raw data. |
| `outputs/` | Inference results, figures, and experiment artifacts. |
| `checkpoints/` | Model weights/checkpoints, including externally trained weights when needed. |

Data, outputs, and checkpoints are ignored by Git to avoid accidentally committing large or private files. Empty folders are retained using `.gitkeep` files.

## Dependencies

Install the packages listed in `requirements.txt` inside a virtual environment:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

| Package | Why it is included |
| --- | --- |
| `numpy` | Numerical arrays and basic raster calculations. |
| `rasterio` | Reading and writing georeferenced satellite raster data. |
| `matplotlib` | Plotting bands, image chips, and evaluation results. |
| `tqdm` | Clear progress bars for longer data-processing and inference jobs. |
| `torch` | Runtime foundation for integrating a separately trained PyTorch model later. |
| `streamlit` | Running the minimal interactive application shell in `app.py`. |
| `pytest` | Running automated checks as project code is added. |

PyTorch installation can depend on your operating system and whether you have a supported NVIDIA GPU. If pip does not select the right build for your hardware, follow the official PyTorch install selector and choose the matching CPU or CUDA command. Rasterio may also require a compatible prebuilt wheel on some platforms; start with the command above and consult its installation guide if installation fails.

## Dataset status

SEN12MS-CR is the current dataset candidate, not a downloaded or configured dependency. Before using it, document the source, license/terms, file organization, band definitions, and any train/validation/test split used by the research. Keep original files in `data/raw/` and place derived files in `data/processed/`.

## Planned workflow

1. Inspect and document the dataset format in `src/data/`.
2. Implement preprocessing as small, independently understandable functions.
3. Define a model adapter in `src/models/` for the separately trained model.
4. Use `src/inference/` to apply that model and save results under `outputs/`.
5. Implement and document metrics in `src/evaluation/`.

No training or model architecture is part of this initial scaffold.

## Reconstruction model interface

`src/models/model_interface.py` defines `ReconstructionModel`, a PyTorch base class for accepting a floating-point image batch shaped `[batch, channels, height, width]` and an optional one-channel cloud mask. Channel counts are provided when constructing a model, so this interface does not assume a final Sentinel-2 band selection. Model implementations provide their reconstruction step and the shared interface validates inputs and output shape.

`DummyReconstructionModel` is a temporary pipeline example, not a trained model: it copies clear pixels and sets masked pixels to zero. It can be removed once a separately trained model is connected. Run its checks with `python -m pytest tests/test_model_interface.py` after installing the listed dependencies.

## Pretrained DSen2-CR no-SAR input contract

`src/preprocessing/dsen2_cr_input.py` contains the checkpoint-specific optical transform. It requires exactly 13 bands, clips values to `[0, 10000]`, converts to `float32`, and divides by `2000`, yielding channel-first `[13, H, W]` values in `[0, 5]`. This is deliberately separate from the generic min-max normalizer.

The SEN12MS-CR dataset catalog gives the optical bands in this sequence: `B01, B02, B03, B04, B05, B06, B07, B08, B8A, B09, B10, B11, B12`. The project exports this as `DSEN2_CR_BAND_ORDER`. A raw NumPy array does not carry band names, so callers must know its provenance; the preprocessing pipeline's `normalization_profile="dsen2_cr"` additionally requires the caller to supply the matching ordered `band_names`.

The direct `run_inference.py` path applies the same transform to the sample HWC array before converting it to a PyTorch batch. See the [SEN12MS-CR dataset description](https://data.gov.de/suche/daten/sen12ms-cra9236) for the documented 13-band sequence.

## Geospatial patch inference with DSen2-CR

`src/inference/dsen2_cr_adapter.py` connects a `PreprocessedSample` from
`src/preprocessing/pipeline.py` to the pretrained no-SAR model. It checks for
the DSen2-CR profile, the documented 13-band order, float32 `[N, 13, H, W]`
patches in `[0, 5]`, and matching binary masks. It sends patches in batches;
the last batch may be smaller. By default it loads
`checkpoints/model_noSARcarl.hdf5` locally. Cloud masks are retained in the
result but are not model inputs for this no-SAR architecture.

Example (replace the illustrative paths with your own aligned single-band
rasters and mask):

```python
from src.inference import run_dsen2_cr_inference
from src.preprocessing.dsen2_cr_input import DSEN2_CR_BAND_ORDER
from src.preprocessing.pipeline import PreprocessingConfig, preprocess_sample

config = PreprocessingConfig(
    band_paths=[f"data/processed/{band}.tif" for band in DSEN2_CR_BAND_ORDER],
    reference_raster="data/processed/reference.tif",
    cloud_mask_path="data/processed/cloud_mask.tif",
    data_min=None,
    data_max=None,
    patch_height=128,
    patch_width=128,
    stride=128,
    cloudy_value=1,
    clear_value=0,
    cloud_mask_nodata_as=None,
    normalization_profile="dsen2_cr",
    band_names=DSEN2_CR_BAND_ORDER,
)
sample = preprocess_sample(config)
result = run_dsen2_cr_inference(sample, batch_size=4, device="cpu")
print(result.reconstructed_patches.shape)  # [patch_count, 13, 128, 128]
```

The returned `ReconstructedSample` includes normalized float32 predictions,
the unchanged mask patches, the preprocessing target-grid metadata, the band
order, and row-major patch positions with valid unpadded extents. This adapter
does not blend overlapping patches or write a georeferenced output raster.
Run the synthetic adapter and local-checkpoint smoke tests with
`python -m pytest tests/test_dsen2_cr_inference.py -q`.

## Stitching patches and writing a GeoTIFF

`src/inference/output_reconstruction.py` reconstructs one channel-first image
from the adapter result. It crops each patch to its recorded valid edge extent
and uniformly averages overlapping pixels. It raises `UncoveredPixelsError`
with a coverage mask and example coordinates if any output pixel has no patch
contribution.

Model outputs remain in normalized units until the caller chooses an output
policy. `convert_dsen2_cr_output(image, clipping="none")` multiplies values by
2000 and preserves negative or above-10000 predictions. Choose `clipping="clip"`
to clamp them to `[0, 10000]`, or `clipping="raise"` to reject them. For
geospatial writing, pass the stitched image, its preprocessing metadata, and a
destination path to `write_reconstructed_geotiff`. The writer uses the stored
target CRS, affine transform, and dimensions; it writes 13 bands and uses the
recorded band names for descriptions. Float32 is the default output dtype and
no nodata value is assigned unless explicitly configured. Overlaps are
averaged uniformly rather than feathered. Synthetic tests do not establish
real-world geospatial accuracy.

```python
from src.inference import (
    convert_dsen2_cr_output,
    reconstruct_patches,
    write_reconstructed_geotiff,
)

mosaic = reconstruct_patches(result)
source_units = convert_dsen2_cr_output(mosaic.image, clipping="clip")
write_reconstructed_geotiff(source_units, mosaic.metadata, "outputs/reconstruction.tif")
```

Run the reconstruction and output writer tests with
`python -m pytest tests/test_output_reconstruction.py -q`.

## Minimal application shell

Install the requirements and launch the foundation UI with:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The current geospatial application workflow requires 13 separate, ordered
single-band GeoTIFFs, a reference raster with authoritative CRS/transform, and
a trustworthy cloud-mask raster. The app backend in `src/app_services/`
delegates preprocessing, model inference, patch reconstruction, GeoTIFF
writing, and metrics to existing project modules. A direct multiband upload
adapter and mask-free preprocessing are not available yet. Global image
metrics can be calculated without a mask; cloudy-versus-clear metrics cannot.
The app page is a functional placeholder while the final visual design is
being prepared separately.
