# Multi-sample SEN12MS-CR evaluation

`scripts/evaluate_samples.py` evaluates a small, preselected set of pairs from
a CSV manifest. It does not download data. Keep manifests, arrays, reports,
and comparison PNGs under ignored `data/raw/`, `data/processed/`, or
`outputs/` locations, not in Git.

## Manifest contract

Required CSV columns:

| Column | Requirement |
|---|---|
| `sample_id` | Exact sample identifier, unique in the manifest. |
| `cloudy_id`, `target_id` | Both must exactly equal `sample_id`; this prevents pairing different patches. |
| `cloudy_path`, `target_path` | `.npy` arrays, HWC, exactly 13 channels, same dimensions. Relative paths resolve from the CSV directory. |
| `band_order` | Comma-separated labels exactly `B01,B02,B03,B04,B05,B06,B07,B08,B8A,B09,B10,B11,B12`. This is a manifest declaration; NumPy does not encode channel names. |
| `source` | Human-readable source/provenance, such as dataset, season, scene, patch, and retrieval route. |
| `mask_path` | Optional `.npy` binary mask. Leave blank if no trustworthy matching mask exists. |
| `mask_sample_id` | Must equal `sample_id` when a mask is supplied. |
| `mask_provenance` | Required when a mask is supplied. |

Masks must have `[H,W]` or `[H,W,1]` shape and contain only `0=clear` and
`1=cloudy`. No nodata or ambiguous labels are accepted.

## Run

```powershell
python scripts/evaluate_samples.py `
  --manifest outputs/my_subset/manifest.csv `
  --output-dir outputs/my_subset/run_01 `
  --checkpoint checkpoints/model_noSARcarl.hdf5 `
  --device cpu
```

The arrays are transformed with the existing clip-to-`[0,10000]` then divide
by `2000` input preprocessing. Predictions are converted back to optical units
without clipping. MAE, RMSE, and PSNR use the explicit default data range
10000. Cloudy input baseline metrics are included. CSV contains one row per
sample, including failures and runtime. JSON reports mean, median, and
population standard deviation across successful samples. Up to three RGB
comparisons are saved with a target-derived display stretch shared across
all panels per sample; display
stretching does not alter metrics. Existing reports are never overwritten.

The current evaluation accepts local NumPy arrays only. The Hugging Face
mirror stores season/scene Parquet files with identity fields and binary
cloudy/target arrays, but obtaining rows must be done separately and each
download must be independently verified before adding it to a manifest.
Array band labels are declarations rather than embedded metadata. The script
does not calculate SSIM or infer cloud masks.
