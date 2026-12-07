# Sentinel-2 Cloud Removal

A Streamlit app that keeps cloud segmentation visible and then produces a cloud-removed image. It supports:

- **13-band Sentinel-2 L1C:** CloudSEN12+ predicts clear, thick-cloud, thin-cloud, and cloud-shadow classes. The included DSen2-CR no-SAR model reconstructs masked pixels from the 13 optical bands while retaining clear input pixels.
- **Single-band or RGB:** CLIPSeg predicts a cloud mask. Add an aligned clearer-date image to replace masked pixels with observed pixels from that date.
- **Single-band temporal mode:** compares a target and earlier baseline on the same grid, displays the positive-change mask, and creates an experimental temporal fill from the baseline.
- **Metrics and exports:** cloud coverage, class counts, projected area where available, optional mask accuracy metrics, and downloadable GeoTIFF outputs.

For model reconstruction, use all 13 Sentinel-2 L1C bands in this order: `B01, B02, B03, B04, B05, B06, B07, B08, B8A, B09, B10, B11, B12`. If the TIFF has these band descriptions, the app reorders them automatically; otherwise it assumes that order. Values in reflectance `[0, 1]` are scaled for DSen2-CR and returned in the original scale. Digital-number values in `[0, 10,000]` are used directly. The DSen2-CR checkpoint is downloaded from the [official DSen2-CR repository](https://github.com/ameraner/dsen2-cr) on first use and cached under `checkpoints/`.

Single-band and RGB inputs can be segmented, but DSen2-CR needs all 13 spectral bands. For those inputs, provide a clearer aligned date to make a pixel-replacement result. Replacements require identical band count, dimensions, CRS, and affine transform. Cloud and shadow predictions can be wrong, and the reconstruction under thick cloud is an estimate rather than observed ground truth. Temporal positive changes can also come from land cover, vegetation, or lighting changes.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Upload one, three, or 13-band GeoTIFFs, or choose one of the bundled samples from the app dropdown. The samples include a no-CRS demo raster and a real, georeferenced CloudSEN12 Sentinel-2 L1C scene from South America. The dataset is published under CC0; see the [CloudSEN12+ dataset card](https://huggingface.co/datasets/isp-uv-es/CloudSEN12Plus) and [TACO L1C catalog](https://huggingface.co/datasets/tacofoundation/cloudsen12).

- [Demo sample, 512 × 512](data/samples/cloudsen12_13band_example.tif)
- [South America mixed-cloud scene](data/samples/cloudsen12_l1c_south_america_mixed.tif)

Reflectance in the real scene is stored as Sentinel-2 L1C digital numbers.

Inputs are limited to 4 million pixels; large DSen2-CR scenes may take several minutes on CPU.

Upload an aligned reference mask to calculate accuracy, precision, recall, F1, IoU, and mean IoU. The 4-class output uses `0 = clear`, `1 = thick cloud`, `2 = thin cloud`, `3 = cloud shadow`, and `255 = nodata`. The binary mask uses `0 = clear`, `1 = cloud or shadow`, and `255 = nodata`.

## Project layout

```text
app.py                     Upload, segmentation preview, reconstruction preview, metrics, and downloads
src/segmentation/          Pretrained cloud models and temporal baseline
src/models/                DSen2-CR architecture and checkpoint loader
data/samples/              Demo and South America sample GeoTIFFs
```
