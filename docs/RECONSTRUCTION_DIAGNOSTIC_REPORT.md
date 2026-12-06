# Reconstruction Error Diagnostics — p100, p101, p102

Run date: 2026-12-06
Scope: the existing spring / scene 1 patches p100, p101, and p102, evaluated
with both local no-SAR checkpoints. This report describes these three patches
only; it is not a dataset-wide quality claim.

## Summary

- Six fresh CPU inference runs (three samples × two checkpoints) completed
  successfully in 91.65 seconds of summed inference time. Every output was
  saved under `outputs/reconstruction_diagnostics/predictions/`; none of the
  previous predictions was replaced.
- Both checkpoints improve whole-image MAE, RMSE, and PSNR relative to the
  cloudy array on all three samples. CARL has the lower whole-image MAE on all
  three, by 38.89–42.14 raw units versus Plain.
- Both checkpoints have a substantial negative whole-image bias. Under the
  project's declared channel order, 11 of 13 channels have lower prediction
  means than their targets in every patch; B09 and B10 have positive bias.
- The B09 reconstruction's mean is about 2.0–2.17 times the target mean and
  its spatial correlation with target is close to zero. Its positive MAE
  comparison against the cloudy input does not mean that its spectral values
  or spatial pattern are well reconstructed.
- B10's cloudy-input MAE is only 3.37–4.02, while model MAE is 9.00–11.42.
  Both checkpoints worsen B10 relative to the cloudy input in all three
  patches. That band is a poor example for reporting a percent “improvement”
  without its baseline error.
- A cyan/blue vertical artifact is visible near the right edge of p102 in
  both reconstructions and not in the displayed target. It is shared between
  checkpoints and not unique to CARL or Plain. Its cause cannot be isolated
  from these arrays.
- No trustworthy pixel cloud mask exists for these samples. All scores are
  whole-image scores; no cloud-only or clear-only result is claimed.
- The cloudy arrays' record provenance, pairing, and physical band labels
  remain unresolved as described in
  `docs/CLOUDY_INPUT_PROVENANCE_AUDIT.md`. Metric interpretation is therefore
  conditional on the sample labels and declared array order being correct.

## Inputs and procedure

The inspected input locations were:

| Sample label | Cloudy and target arrays |
|---|---|
| p100 | `data/raw/sen12ms-cr/sample/cloudy.npy`, `target.npy` |
| p101 | `data/raw/sen12ms-cr/hf_recovered/spring_scene1_p101/cloudy.npy`, `target.npy` |
| p102 | `data/raw/sen12ms-cr/hf_recovered/spring_scene1_p102/cloudy.npy`, `target.npy` |

All are read as HWC arrays with 13 channels. Inference used
`preprocess_dsen2_cr_optical()` (`clip(0, 10000) / 2000`, float32, channel-first),
then the existing `DSen2CR` and strict `load_dsen2_cr_hdf5_weights()` path.
The target was never passed to the model. Model output was multiplied by
2,000 to return to the arrays' raw units. Both unclipped output and a separate
`clip(0,10000)` evaluation copy were scored; no clipping was inserted into
inference.

The script records sample/checkpoint SHA-256 hashes, runtime versions,
per-inference runtime, and failure status in `run_manifest.json` and
`inference_runtime.csv`. The six runs all completed without failure. The
sample and checkpoint hashes in the manifest identify exactly what this run
used. Re-run from the project root with:

```powershell
.\.venv\Scripts\python.exe scripts/run_reconstruction_diagnostics.py
```

The script writes only under `outputs/reconstruction_diagnostics/`.

## Whole-image metrics

Metrics are computed over every pixel and all 13 channels in the original
array units. PSNR uses a fixed data range of 10,000. Signed bias is
`prediction - target`: negative means underprediction. Cloudy input is left
unclipped. These are full-image metrics, not cloud-region measurements.

| Sample | Input/checkpoint | MAE | RMSE | PSNR (dB) | Mean signed bias |
|---|---|---:|---:|---:|---:|
| p100 | Cloudy input | 1448.07 | 2163.17 | 13.298 | +880.42 |
| p100 | CARL, unclipped | 421.50 | 574.22 | 24.818 | −338.07 |
| p100 | Plain, unclipped | 460.39 | 617.00 | 24.194 | −395.26 |
| p101 | Cloudy input | 1195.94 | 1712.87 | 15.326 | +621.88 |
| p101 | CARL, unclipped | 392.50 | 535.31 | 25.428 | −309.89 |
| p101 | Plain, unclipped | 434.64 | 586.52 | 24.634 | −373.00 |
| p102 | Cloudy input | 1613.79 | 2198.19 | 13.159 | +1293.60 |
| p102 | CARL, unclipped | 408.16 | 554.56 | 25.121 | −335.23 |
| p102 | Plain, unclipped | 448.26 | 603.64 | 24.385 | −387.84 |

The full CSV also includes median absolute error, 90th and 95th percentile
absolute error, the negative-output percentage, the above-10,000 percentage,
and MAE change relative to cloudy input. The MAE reductions versus cloudy
input are 70.89%, 67.18%, and 74.71% for CARL (p100, p101, p102), and 68.21%,
63.66%, and 72.22% for Plain.

Across the three patches, the unweighted mean of per-sample MAE is 407.39 for
CARL (population standard deviation 11.85), 447.77 for Plain (10.52), and
1419.27 for cloudy input (171.80). Mean PSNR is 25.122 dB for CARL, 24.404 dB
for Plain, and 13.927 dB for cloudy input. These are descriptive summaries
of three adjacent patches from one labeled scene, not independent samples
from the dataset.

## Per-band findings

`per_band_metrics.csv` records target and prediction mean, median and standard
deviation; bias, MAE, RMSE, PSNR, Pearson correlation; prediction-to-target
mean ratio; and negative/above-10,000 percentages for all 13 declared bands
and each sample/checkpoint. The project-declared names are used for indexing;
the arrays themselves have no embedded band names.

For both checkpoints, prediction means are below target means in B01–B08,
B8A, B11, and B12 for all three patches. Under the declared channel mapping,
the mean prediction-to-target ratios for CARL are approximately 0.62–0.97 on
those bands. The largest mean underprediction ratios occur in B12 (0.62–0.67),
B8A (0.76–0.78), B07 (0.75–0.78), and B11 (0.71–0.73). Plain is generally
more under-bright in these bands. Low correlations in B06–B8A (roughly
0.15–0.25) also indicate that matching global means would not recover their
spatial detail.

| Declared band | Cloudy-input MAE, mean across patches | CARL MAE, mean | Plain MAE, mean | Interpretation |
|---|---:|---:|---:|---|
| B09 | 602.10 | 367.50 | 348.26 | MAE is lower than cloudy input, but all three predictions have strong positive bias and mean ratios 2.04–2.17 (CARL), 1.99–2.09 (Plain); correlations are near zero. The percentage improvement alone is misleading. |
| B10 | 3.77 | 10.23 | 10.41 | Both models are worse than cloudy input. Baseline errors are unusually small, so percent-change denominators are small; report absolute values and baseline alongside any percentage. |

For B09 the prediction bias is almost equal to MAE in each patch, showing
that the errors are overwhelmingly one-sided positive. For B10, positive bias
and above-target mean ratios occur despite the tiny input baseline error.
These findings are conditional on the declared band names; the local cloudy
array's channel identities are not independently verified.

`per_band_improvement.csv` is the direct band-by-band comparison against the
cloudy input. `carl_vs_plain_per_band.csv` records paired checkpoint metrics.
Carl has lower MAE in 12 of 13 declared bands in each patch; Plain has lower
B09 MAE in all three. Neither checkpoint improves B10 over the cloudy input.

## Spatial diagnostics

The figures under `outputs/reconstruction_diagnostics/figures/` show cloudy,
Carl, Plain, and target RGB using a single stretch derived from the target
RGB channels. The spatial error figures show 13-band mean absolute error,
13-band mean signed error, and RGB absolute error for both checkpoints on
common scales. The full 4×4 regional scores and upper/lower-half statistics
are in `regional_metrics.csv`.

The highest regional MAE locations differ by patch: p100 grid row 2/column 1,
p101 row 3/column 4, and p102 row 3/column 2 for both checkpoints. The upper
versus lower half pattern also changes: p100 upper half is worse, p101 lower
half is slightly worse for CARL, and p102 lower half is substantially worse.
There is no single repeated north/south error trend across all three.

The low/dark reconstruction appearance is not explained solely by using a
different display stretch: all four panels use the same per-band stretch
derived from the target. The negative whole-image bias and the negative
per-band biases listed above confirm numerical underprediction relative to
these target arrays in most declared optical bands. However, the lack of a
verified cloudy-to-target record link and a trustworthy cloud/shadow mask
means these discrepancies cannot be assigned specifically to model failure,
residual cloud/shadow, temporal change, or a wrongly paired input.

The outer eight-pixel border MAE is lower than the interior MAE in all six
sample/checkpoint cases. This argues against a broad whole-border error
increase, but does not rule out local edge artefacts. For p102, the vertical
cyan/blue streak is visible in both outputs near the right edge. It is not
visible in the target under the same display stretch. The two checkpoints
share this feature, and their per-pixel absolute-error maps are highly
correlated (0.905–0.935), so it is not specific to a single checkpoint. The
arrays alone cannot distinguish a model response to an input anomaly, a
boundary effect, a data pairing/channel issue, or another cause.

CARL has lower absolute error than Plain at 61.86–64.57% of individual
pixel-band values, depending on patch. The spatial correlation between their
13-band mean absolute-error maps is 0.905–0.935. Their predictions differ by
mean absolute 92.69–99.20 raw units, or 22.71–25.27% of CARL's target MAE.
Thus, their global ranking is consistent here, but their predictions are not
identical; both preserve many of the same spatial error structures.

The three arrays were evaluated directly at matching `256×256` dimensions;
this run did not resample or geospatially reproject them. The corresponding
cloud-free target arrays have previously been verified pixel-for-pixel
against named target GeoTIFFs, but no matching cloudy GeoTIFF is available to
verify its source grid against the target. Therefore, this diagnostic cannot
rule out a cloudy/target source alignment or pairing issue. No resolution
difference was demonstrated as the cause of any map feature.

## Clipping and physically constrained output

Unclipped predictions contain 0.57–0.68% negative values for CARL and
0.69–0.84% for Plain. Neither checkpoint has a value above 10,000 in these
outputs. Clipping to `[0,10000]` changes the mean MAE by only about 0.04 raw
units across samples and increases mean PSNR by about 0.00002 dB. It slightly
improves these target-based metrics because negative predictions are moved
toward nonnegative targets, but this is numerically negligible.

The unclipped predictions are the model's actual output. Clipping is an
explicit physical-range constraint for an exported optical product; it is a
separate postprocessing choice and should not be presented as evidence that
the reconstruction itself improved. `overall_metrics.csv`,
`per_band_metrics.csv`, and `regional_metrics.csv` contain independent rows
for both clipping policies.

## What the evidence says about likely causes

### Not supported as a major cause: HDF5 conversion or core architecture

The Phase B tensor audit matched all 68 converted tensors per checkpoint
exactly. In addition, existing artifacts in
`outputs/p100_keras_torch_equivalence_2026-12-05/` document an actual
TensorFlow 2.21/Keras 3.15 CPU core-path comparison at 84 activation points.
The final max absolute difference was `1.14e-5` and mean absolute difference
`4.45e-7` normalized units. This is far too small to explain the hundreds of
raw units of reconstruction error measured here. The test assembled the
upstream core in Keras; it did not deserialize an original model graph from
the weights-only HDF5. This is strong evidence against a PyTorch numerical
implementation error in the 13-channel core, not proof about historical
optional output packaging.

### Still unresolved: sample identity, bands, pairing, and alignment

The cloudy source arrays have no embedded geospatial metadata or band names,
and their record-level connection to the target rows remains unverified.
The target pixels are verified, but a verified target alone does not prove
the cloudy partner is correctly matched. An input channel permutation or
wrong cloudy-target pair could produce large, systematic errors without a
shape or dtype failure. The existing array path does no geospatial alignment,
so it also cannot verify the missing cloudy raster's CRS/transform. These are
important unresolved data questions, not evidence that the current aligner
is wrong.

### Temporal and mask limitations

No exact acquisition dates or trustworthy per-pixel cloud/shadow labels are
available. Temporal surface changes, cloud shadows, and residual cloud
contamination cannot be separated from model prediction error here. The
reported scores mix clear, cloudy, shadowed, and potentially changed pixels.

## Recommended next experiments

1. Recover the exact cloudy p100/p101/p102 records or GeoTIFFs and compare
   their values to these arrays; establish their band ordering from
   authoritative metadata/loader provenance and inspect cloudy-grid metadata.
2. Obtain a correctly matched pixel cloud/shadow mask and acquisition dates;
   then report cloud, clear, and shadow region scores separately.
3. Repeat the evaluation on a broader, independently selected set of scenes
   and seasons before making general performance statements.
4. Keep clipping as an explicit export policy. Do not use the tiny metric
   delta to justify changing model output behavior.
5. Only after the data identity and channel mapping are settled, test
   candidate spectral calibration or output policies on a separate held-out
   evaluation set; do not tune parameters against these same targets.

No implementation fix or postprocessing change is justified by this
diagnostic alone. No checkpoint or prediction was tuned to the targets.

## Artifacts

- `scripts/run_reconstruction_diagnostics.py` — reproducible CPU inference,
  metric, clipping, regional, and figure generation.
- `outputs/reconstruction_diagnostics/overall_metrics.csv`
- `outputs/reconstruction_diagnostics/cloudy_input_baseline.csv`
- `outputs/reconstruction_diagnostics/aggregate_metrics.csv`
- `outputs/reconstruction_diagnostics/per_band_metrics.csv`
- `outputs/reconstruction_diagnostics/cloudy_input_per_band.csv`
- `outputs/reconstruction_diagnostics/per_band_improvement.csv`
- `outputs/reconstruction_diagnostics/regional_metrics.csv`
- `outputs/reconstruction_diagnostics/carl_vs_plain.csv`
- `outputs/reconstruction_diagnostics/carl_vs_plain_per_band.csv`
- `outputs/reconstruction_diagnostics/inference_runtime.csv`
- `outputs/reconstruction_diagnostics/run_manifest.json`
- `outputs/reconstruction_diagnostics/predictions/` — six unclipped outputs,
  isolated from prior baselines.
- `outputs/reconstruction_diagnostics/figures/` — six visual comparisons and
  spatial-error plots.

No production model/preprocessing code, source arrays, or pre-existing
predictions were modified. The diagnostics script was run successfully;
existing tests were not run because production/test code was not changed.
