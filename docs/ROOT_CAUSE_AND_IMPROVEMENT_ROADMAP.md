# Root Cause Prioritization and Improvement Roadmap

**Project:** Sentinel-2 Cloud Removal
**Date:** 2026-12-06
**Scope:** Evidence synthesis and experiment planning only. No code, data, checkpoints, predictions, or baselines were modified.

## 1. Executive summary

The current pretrained DSen2-CR CARL checkpoint substantially improves whole-image error over the cloudy input on all three evaluated patches. CARL also has lower MAE than the Plain checkpoint on all three. These results are conditional: the three patches are adjacent pieces of one spring scene, and the local cloudy arrays do not have record-level provenance, verified pairing, geospatial metadata, or channel labels. They are not a sound basis for tuning or general performance claims.

No production implementation defect has been demonstrated as the cause of the observed dark regions, cyan/blue edge streak, or negative bias. The 68 checkpoint tensors per model were mapped exactly. The assembled Keras-core/PyTorch activation comparison is very close, though the historical complete Keras graph configuration was not recovered. The largest unresolved threats to interpreting the metrics are input identity, band identity, and cloudy/target pairing. Resampling details and source-grid alignment remain unverified for the cloudy arrays.

**Recommended immediate next action:** make one bounded attempt to obtain an authoritative, exact cloudy record for p100–p102 (prefer a row-filtered response under the previously established size limit, or exact cloudy GeoTIFF members if selectively available). Verify record keys and pixel equality before using it. If the exact data cannot be recovered with reasonable effort, stop spending time on those arrays and obtain a small new set of samples with source rasters and metadata intact. Do not begin postprocessing or architecture changes before this gate.

## 2. Verified baseline

The diagnostic CSVs and run manifest under `outputs/reconstruction_diagnostics/` report unclipped predictions in raw data units; PSNR uses data range 10,000. The inference input transform recorded in the manifest is `clip([0,10000]) / 2000`, and model outputs were multiplied by 2,000 for comparison. The target was not used as model input. The cloudy-input metric is computed on the unmodified cloudy arrays.

| Sample | Cloudy MAE | CARL MAE | Plain MAE | CARL RMSE | Plain RMSE | CARL PSNR (dB) | Plain PSNR (dB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| p100 | 1448.07 | 421.50 | 460.39 | 574.22 | 617.00 | 24.818 | 24.194 |
| p101 | 1195.94 | 392.50 | 434.64 | 535.31 | 586.52 | 25.428 | 24.634 |
| p102 | 1613.79 | 408.16 | 448.26 | 554.56 | 603.64 | 25.121 | 24.385 |

Across the three patches, the unweighted mean MAE is 407.39 for CARL, 447.77 for Plain and 1419.27 for cloudy input. These are descriptive summaries of three adjacent patches from one labeled scene, not independent scene-level evidence.

Additional evidence from `RECONSTRUCTION_DIAGNOSTIC_REPORT.md` and its CSVs:

- Both checkpoints have negative overall signed bias on all three arrays. Most declared bands are underestimated; B09 is strongly positively biased and has near-zero correlation. B10 model MAE (about 9–11) is worse than its cloudy input MAE (about 3.4–4.0).
- CARL beats Plain in whole-image MAE on all three patches. That establishes only a local ranking for these samples and this target pairing.
- A cyan/blue vertical feature near the right edge of p102 appears in both checkpoint outputs. Their error maps are highly correlated, so the feature is shared, not unique to one checkpoint. Its source is unknown.
- Clipping predictions to `[0,10000]` changes mean MAE by only about 0.04 units and mean PSNR by about 0.00002 dB. This is negligible and is not a reconstruction fix.
- No trustworthy pixel-level cloud mask is available, so all reported scores are whole-image scores. No cloud-region result is established.

The clear target arrays for p100–p102 match their named clear GeoTIFF pixels exactly. The cloudy payloads decode consistently to the local arrays, but the payloads are not tied to an authoritative source record. The expected channel sequence is supported by original DSen2-CR conventions, but not independently verified for these cloudy arrays.

### Architecture evidence and limits

The architecture/checkpoint audit reports exact conversion agreement for all 68 tensors per checkpoint (34 kernels and 34 biases), with no unexpected/missing tensors. A separately assembled Keras core and the PyTorch core were compared at 84 activation points on p100; the final maximum absolute difference was about `1.14e-5` normalized units and mean absolute difference about `4.45e-7`. The weights-only HDF5 files have no `model_config`, so this is strong evidence for the convolutional core, not a full deserialization/equivalence proof for every historical Keras output option.

The requested `docs/RECONSTRUCTION_ACCURACY_AUDIT.md` was not present at the time of this synthesis. Its absence is recorded rather than assumed to be equivalent to another report. The available reconstruction diagnostic, provenance, architecture, spatial-alignment, backlog, and recovery documents were read and cross-checked against existing diagnostic artifacts.

## 3. Issue classification

### Category A — Confirmed implementation problems

No confirmed numerical defect in the DSen2-CR convolutional core, checkpoint conversion, or model input normalization has been demonstrated by the inspected evidence.

| Issue / evidence | Affected component | Expected impact | Proposed correction | Verification |
|---|---|---|---|---|
| Application inputs are restricted to 13 ordered single-band files plus a reference raster and explicit mask. `src/app_services/validation.py` rejects multiband inputs and missing masks; this is a confirmed capability gap, not evidence that current `.npy` predictions are numerically wrong. | App-service ingestion and preprocessing interface | Prevents direct use of common multiband GeoTIFF uploads and blocks a no-mask workflow, even though no-SAR model inference itself does not consume the mask. | Only implement an adapter or mask-optional path if a real workflow needs it; keep the geospatial input contract explicit and never fabricate a mask. | Synthetic tests for path order, metadata, nodata and mask-optional handling; verify single-band and multiband representations produce identical aligned tensors when sourced from the same pixels/grid. |
| `preprocess_dsen2_cr_optical()` can validate labels supplied by a caller, but arrays themselves carry no labels. This is an interface limit, not a defect: an asserted `band_names` tuple cannot prove channel identity. | Bare-array preprocessing and evaluation workflows | A wrong channel mapping can pass shape/range validation and invalidate model results. | Bind future samples to provenance metadata (source record, ordered band names and hash); require authoritative channel identity for claimed results. Do not guess from values. | Validate source metadata / documented loader mapping and compare decoded values; have validation fail if required provenance is absent for a scientific evaluation manifest. |

These capability limits should not be “fixed” by altering the pretrained network or assigning metadata to existing arrays without evidence.

### Category B — Data limitations and uncertainties

| Issue | Evidence missing / current status | Recovery feasibility | Can work continue? | Required disclosure |
|---|---|---|---|---|
| Cloudy payload provenance | No saved row response, source checksum linkage, or matched cloudy GeoTIFF for p100–p102. Local `.bin`/`.npy` decoding is internally consistent but does not establish identity. | A one-row Hugging Face filter request is documented as a targeted route, but prior project DNS lookup failed. Exact official archive-member retrieval was not established. | Yes for software and diagnostic tooling; no for treating current metrics as verified paired-sample performance. | Identify arrays as locally labeled/unverified cloudy inputs; do not claim record-level identity. |
| Cloudy-to-target pairing | Targets match named clear TIFFs; cloudy arrays have no independently verified connection to those records. | Feasible if an authoritative same-row payload or exact cloudy TIFF is retrieved and compared. | Continue only as provisional analysis. | Pairing remains unverified until record key and content match are established. |
| Cloudy band identity | Array schema is HWC with 13 values but no band names. Expected DSen2-CR ordering is convention-level evidence. | Feasible with exact source TIFF plus authoritative channel-order/extraction documentation; a bare mirror row may establish bytes/pairing but not geospatial or named-band metadata. | A model smoke run is possible but spectral interpretation is conditional. | Label reported bands as declared, not independently measured. |
| Cloudy source grid and resampling | No cloudy TIFF CRS/transform/resolution; SEN12MS-CR common-grid/co-registration is documented, but exact upstream 20 m/60 m resampler and grid construction are not established. | Recover source rasters or generation metadata. The source preprocessing kernel may remain unavailable even with TIFFs. | Yes for array-level evaluation once identity is known; geospatial alignment claims require source grid evidence. | Do not infer common grid from equal 256×256 array shape or attribute artifacts to resampling. |
| Pixel cloud/shadow mask | No trustworthy per-pixel mask. Cloud coverage percentages are not pixel labels. | Search for an official matching mask, or generate a clearly labeled *estimated* mask for exploratory work only. | Global metrics can be computed; cloud/clear regional performance cannot. | No cloud-only metric claim without a verified mask and semantics. |
| Acquisition metadata | Exact dates/times and time gap for each local pair are absent. | May be recoverable from original products or record metadata if source products are available. | Yes, but temporal effects remain confounded. | Same-season pairing does not establish simultaneous acquisition or zero surface change. |

### Category C — Possible model limitations

These are hypotheses, not demonstrated architectural defects.

| Observation | Evidence | Interpretation and limit |
|---|---|---|
| No-SAR configuration | Checkpoint and network have 13 optical input/output channels and do not consume SAR. | Without SAR, the model lacks an additional modality that might help resolve obscured regions. This alone does not show SAR would improve these exact samples. |
| Negative reconstruction bias / darker appearance | CARL mean signed bias is about −310 to −338; Plain about −373 to −395 raw units. Most declared channel means are below target. | Consistent with under-reconstruction on these arrays, but could also reflect wrong input identity/order, pair mismatch, temporal changes or unknown label mapping. |
| B09 behavior | Declared B09 means are roughly 2× target and correlations are near zero. | Conspicuous learned/pipeline behavior if labels are correct; channel identity is not verified, so do not call it a physical B09 defect yet. |
| B10 behavior | Model MAE is worse than cloudy baseline despite small absolute errors. | Could reflect checkpoint behavior or a mislabeled/low-dynamic-range channel. Do not remove or rescale the band from this evidence alone. |
| Shared spatial streak | Visible in p102 for both checkpoints. | Could originate in common input, shared model response, target/pair discrepancy, border effects or alignment. No root cause established. |
| CARL vs Plain | CARL lower whole-image MAE on three adjacent patches; Plain lower B09 MAE, per report. | Useful checkpoint selection evidence for this narrow set only; not a universal checkpoint ranking. |

### Category D — Evaluation limitations

- Only p100, p101 and p102 are evaluated; these are adjacent patches in one spring scene. They do not sample independent geography, season, cloud regimes or land cover.
- The cloudy identity, pairing and channel order remain unverified. This can invalidate interpretation of every comparison with a target, even though target-array decoding is verified.
- Without a trustworthy pixel mask, cloudy, shadowed, clear and changed areas are mixed in whole-image metrics.
- Exact acquisition dates are unavailable; temporal/illumination/land-cover change may contribute to pixelwise differences.
- Original resampling details for the distributed 20 m/60 m bands are unknown, and cloudy source grids cannot be compared.
- Core Keras/PyTorch equivalence is strong, but complete historical model graph/configuration equivalence is not established.
- Three-patch descriptive aggregates are not independent statistical evidence; no confidence interval or generalization result is justified.

## 4. Ranked root-cause hypotheses

Ranks reflect how urgently a hypothesis should be checked, combining potential to invalidate interpretation with low-cost discriminating tests. They are not numerical probabilities.

| Rank | Hypothesis | Supporting evidence | Contradicting / limiting evidence | Confidence | Low-cost discriminating experiment |
|---:|---|---|---|---|---|
| 1 | Cloudy channel ordering is wrong or otherwise unverified. | No local channel labels; a wrong permutation can produce valid-shaped tensors and spectral errors. B09/B10 results are unusual under declared labels. | Original DSen2 loader preserves stored TIFF order and upstream channel-index comments support the expected convention. This is not connected to these bare arrays. | High confidence that the uncertainty is real; low confidence that the order is actually wrong. | Recover the exact source record/TIFF; verify the payload byte-for-byte; establish channel sequence from authoritative release/extraction metadata. Do not use target-driven permutation search. |
| 2 | Cloudy array is mispaired with the target or wrong scene/patch. | Target is independently verified, while cloudy files have only local labels and no row proof. | The declared labels and adjacent matching target IDs are consistent with dataset naming conventions. | High confidence that pairing remains unverified; unknown whether it is wrong. | Retrieve the exact record key and compare both cloudy and target payloads. If no row route works, inspect exact archive member and values. |
| 3 | Cloudy-target spatial grids differ or source preprocessing/resampling differs. | No cloudy source georeferencing; source bands have multiple native resolutions; equal array shape proves no grid equality. A grid shift can inflate edge errors. | SEN12MS-CR is described as co-registered; local targets are consistent 10 m grids. No direct mismatch evidence exists. | Moderate as a risk; low as an established explanation. | Compare exact cloudy TIFF CRS/transform/bounds/resolution and pixels to corresponding array; map onto target grid only using authentic metadata. |
| 4 | Spatial artifact originates in the cloudy input/pair rather than reconstruction. | The cyan/blue streak is shared by Carl and Plain, and their error maps are strongly correlated. | Both models share a backbone and could share a learned response; only one scene's adjacent patches are available. | Low-to-moderate. | On verified cloudy source, inspect each band and input tensor at the streak location, compare source TIFF and array, and determine whether the feature is already present before inference. No target-guided correction. |
| 5 | Pretrained no-SAR DSen2-CR has a limitation for these obscurations or spectral bands. | Both checkpoints have substantial negative bias and shared error structure; B09/B10 stand out conditionally. | Data identity/channel order unresolved; model improves global MAE substantially on all three provisionally paired arrays. | Moderate as a possible limitation, not a defect finding. | After data validation, evaluate fixed checkpoints on a preregistered broader sample set, with trustworthy cloud masks if available; compare cloud/clear regions and bandwise metrics. |
| 6 | Band-specific learned behavior drives spectral artifacts. | B09 near-zero correlation and B10 worse than cloudy baseline; some bands repeatedly underpredicted under declared mapping. | Channel labels are not attached to arrays; only three adjacent patches and no cloud masks. | Moderate conditional on band mapping. | First confirm channel names. Then report per-band metrics and residual maps across independent samples; do not tune per-band multipliers against evaluation targets. |
| 7 | Radiometric preprocessing differs from the original inference path. | Any scale/clip mismatch would affect all channels and can cause bias. | Original transform is verified as clip 0–10000 then `/2000`; current utility uses this exactly, model tensor is [B,13,H,W], and core Keras/PyTorch comparison is close. | Low for current path; still worth a reproducibility check on verified source. | Feed the same verified raster pixels through original loader and current utility; compare resulting model input arrays exactly or report per-element deltas. No target needed. |
| 8 | Keras/PyTorch operation mismatch explains the errors. | Historical complete model graph was not deserialized; original HDF5 lacks model config. | 68/68 tensors match exactly per checkpoint; 84 core activation comparisons and final outputs differ only by ordinary small floating-point amounts. | Low for the core; residual uncertainty for full graph packaging/configuration. | Re-run a small fixed-input comparison using the exact original core and inference configuration if available; compare intermediate activations and final 13-channel image output. Do not alter weights. |

## 5. Prioritized improvement roadmap

### Priority 1 — Must resolve before trusting further improvements

1. **Time-boxed provenance recovery for the three existing patches.** Attempt only the exact record/member, with a strict response-size cap. Verify season/scene/patch identifiers first, decode according to documented dtype/layout, and compare both arrays exactly. Preserve fetched data in a new ignored experiment directory. Do not use a filename-only match as proof.
2. **Establish channel mapping and source grid.** Prefer an authoritative cloudy GeoTIFF and source loader/extraction description. Record CRS, affine transform, dimensions, resolution, bounds, nodata, descriptions/tags, pixel values and hashes. If TIFF channel descriptions are absent, channel-order proof must come from upstream release/extraction documentation plus stored-order read logic.
3. **If recovery fails, replace the evaluation inputs rather than endlessly patching provenance.** Select a small set of samples whose cloudy and target sources, channel order and geospatial metadata can be verified. Keep the old p100–p102 results as provisional historical diagnostics.
4. **Freeze an evaluation contract before comparing improvements.** Use fixed input preprocessing (`clip[0,10000]/2000` unless authoritative source evidence warrants a correction), explicit output policy, fixed data range and a documented split. Obtain a trustworthy cloud/shadow mask before claiming cloud-specific improvement.

### Priority 2 — High-value improvements

1. **Reproduce the reference inference tensor.** On a verified cloudy source, compare current preprocessing output against original DSen2-CR loader output for exact same pixels and channel order. This tests data layout, radiometric scaling and any loader-side operation without using targets.
2. **Run a small, independent real-sample evaluation.** Include multiple scenes and preferably seasons/cloud conditions, with exact pairing and hashes. Report per-sample distributions, not only pooled means. Keep samples from the same scene/group together when creating train/validation/test partitions if any future training is contemplated.
3. **Separate spatial and spectral assessment.** Once masks exist, report cloud, clear, and shadow regions separately, plus per-band metrics and spatial maps. Report global metrics alongside rather than replacing them.
4. **Compare CARL and Plain as fixed candidates on the verified set.** Select neither from three adjacent patches alone; establish the comparison protocol before inspecting scores on a held-out set.

### Priority 3 — Optional experiments and longer-term model improvements

1. **Resampling sensitivity.** Only after source grids and the original data preparation are better understood, compare explicitly documented resampling variants on a verified evaluation set. Treat the historical method as the reference when recovered; avoid selecting a method from one sample's target score.
2. **Postprocessing policy.** Retain raw output. Evaluate clipping as a physical export policy separately; existing evidence says it has negligible metric effect. Do not use brightness multipliers, per-image histogram matching, or target-derived correction factors.
3. **Alternative architecture or SAR-enabled model.** Consider this only after correct data and baseline performance are established. The current checkpoints are no-SAR and cannot test a SAR-enabled architecture. Any new model requires a separate training/validation design and should not replace the pretrained baseline without held-out evidence.

## 6. Controlled experiment plans

All experimental outputs should be written to new directories under an ignored location such as `outputs/experiments/<experiment-id>/`. Preserve current prediction files and checkpoint hashes. Do not select hyperparameters against the same samples reported as final evaluation.

### Experiment 1 — Exact record and array identity

- **Hypothesis:** local cloudy and target arrays correspond to the declared SEN12MS-CR row IDs.
- **Inputs:** p100–p102 local binaries/arrays and one exact filtered row or exact cloudy/clear TIFF pair.
- **Procedure:** verify response/member IDs before decoding; compare shape, dtype, byte count, hashes and every decoded value; save a provenance manifest. For TIFFs, separately compare source grid and band descriptions/tags.
- **Held constant:** do not run inference or change any existing files.
- **Compare:** exact element match counts and max absolute differences; metadata and hashes.
- **Interpretation:** exact cloudy+target match verifies content identity to the recovered record; target-only match does not verify the cloudy half. A mirror row without geospatial fields still cannot prove CRS/transform.
- **Risk/limit:** network or archive may be inaccessible; a schema key by itself is insufficient.

### Experiment 2 — Channel and normalization path parity

- **Hypothesis:** current model tensor equals the original DSen2-CR optical input for the same authoritative raster pixels.
- **Inputs:** verified cloudy TIFF/record and original `dataIO.py` path, where feasible.
- **Procedure:** preserve source channel order; create tensors through each preprocessing path; compare all values and report max/mean absolute delta per channel. Do not reorder based on target metrics.
- **Held constant:** same source pixels, same dtype conversion, same spatial grid, same channel order, same `clip[0,10000]/2000` contract.
- **Metrics:** tensor shape/dtype/range and elementwise input deltas; optionally fixed-model output deltas, not quality scores.
- **Interpretation:** equality rules out loader/preprocessing arithmetic differences for that source; a mismatch identifies the operation to inspect before quality evaluation.
- **Risk/limit:** original environment may be unavailable; source files may omit channel labels or exact preparation provenance.

### Experiment 3 — Grid and coverage verification

- **Hypothesis:** cloudy and target rasters share a common pixel grid as documented.
- **Inputs:** exact cloudy and target GeoTIFFs for one patch.
- **Procedure:** compare CRS, affine transform, dimensions, bounds, resolution, nodata and valid-data masks. If source grids differ, use authoritative transforms to compute a reprojection; do not infer transforms from array sizes.
- **Held constant:** do not alter model or choose a target-derived shift.
- **Compare:** direct grid equality, overlap/coverage, and value changes introduced by any required warp. Pixelwise quality comparison is secondary and only after grid provenance is established.
- **Interpretation:** identical grids permit direct pixel pairing; differing valid grids may be reprojectable but require documenting the reference and resampling. Missing metadata blocks spatial verification.
- **Risk/limit:** matching metadata does not prove correct geolocation if source metadata itself is wrong.

### Experiment 4 — Resampling-method sensitivity

- **Hypothesis:** choice of resampling for coarse bands affects the reconstruction or visible artifacts.
- **Inputs:** verified georeferenced source bands with known native resolution and a verified target grid; ideally original release resampling details.
- **Procedure:** compare the documented reference method against one alternative at a time (for example, bilinear vs nearest for continuous imagery only if scientifically appropriate); create separate tensors and output directories. Keep mask resampling nearest.
- **Held constant:** source data, target grid, band order, model/checkpoint, input normalization, patching and evaluation samples.
- **Metrics:** input tensor differences per band, output differences, and on a prespecified held-out set MAE/RMSE/PSNR plus region/band metrics where masks exist.
- **Interpretation:** if inputs differ but outputs/held-out quality do not, resampling is unlikely to explain the measured quality gap; consistent improvements across verified samples may support a preprocessing choice. One-patch target gains are not enough to select a new method.
- **Risk/limit:** the original kernel is currently unknown; comparison cannot claim reproduction of training preprocessing without it.

### Experiment 5 — Fixed-checkpoint validation on independent samples

- **Hypothesis:** the observed bias, B09/B10 behavior, CARL-vs-Plain ordering, and p102 streak generalize beyond one scene.
- **Inputs:** a preregistered sample list with verified identity, pairing, channel mapping and grid; masks for regional results if obtainable.
- **Procedure:** run both checkpoints unmodified with canonical preprocessing; compute cloudy baseline and both prediction metrics; save per-sample outputs and manifest. Use scene-level diversity; do not tune on these targets.
- **Held constant:** model code/weights, evaluation units, data range, output clipping policy, metrics and visualization stretches.
- **Compare:** per-sample and aggregate distributions, per-band results, regional results, runtimes and failures.
- **Interpretation:** repeated patterns support a model/data behavior hypothesis; inconsistent patterns require stratification and wider evaluation. CARL winning a few samples does not prove general superiority.
- **Risk/limit:** mask absence limits cloud-removal attribution; acquisition timing may still affect pixelwise scores.

### Experiment 6 — Full historical graph spot-check (optional)

- **Hypothesis:** the current core comparison omitted an operation in the historical inference graph that changes the 13-channel reconstructed image.
- **Inputs:** exact upstream source revision and inference configuration used for checkpoint creation, same fixed synthetic and verified real inputs.
- **Procedure:** load/assemble the original graph if supported; compare image-producing intermediate activations and final reconstruction. Ignore auxiliary mask/output packaging unless it changes the 13-channel image path.
- **Held constant:** exact checkpoint bytes, input tensor, inference mode, CPU/float32 where feasible.
- **Compare:** per-layer max/mean absolute error and RMSE; output shape and values.
- **Interpretation:** small output deltas would further de-prioritize implementation differences; larger deltas localize an operation requiring investigation.
- **Risk/limit:** legacy dependencies may be difficult to reproduce; current core equivalence is already strong evidence and this is lower priority than input provenance.

## 7. Decision gates

### Is the current DSen2-CR worth retaining?

Retain it as a fixed pretrained benchmark while it has verified tensor conversion and serves as a reproducible baseline. Continue treating it as a candidate for the project only if, on correctly identified independent samples, it provides useful improvement over cloudy input under preregistered whole-image and (where possible) cloud-region criteria without unacceptable clear-region damage or spectral failures. If verified evaluation shows weak or inconsistent benefit, do not keep repairing it merely because it is already integrated; compare a replacement approach under the same protocol.

### Is a preprocessing correction justified?

Make a correction only when authoritative source/preprocessing evidence or a reproducible tensor-parity test identifies a mismatch. First show the correction changes only the intended operation. Then compare on a held-out set under a fixed evaluation plan. Do not adjust band order, scaling, resampling or output brightness by maximizing the current three target scores.

### Is the data trustworthy for numerical evaluation?

For paired pixelwise metrics, require at minimum exact sample IDs, authoritative cloudy-to-target pairing, verified optical band sequence, same-grid evidence or a documented transform-aware alignment, and an explicit radiometric contract. For cloud-region metrics, additionally require a correctly matched pixel-level mask with documented cloudy/clear/shadow and nodata semantics. If any condition is absent, label results provisional and state the gap.

### Should a new architecture be considered?

Consider replacement when the input contract and evaluation set are trustworthy and the current checkpoint fails preregistered quality goals, shows repeated unacceptable band/region behavior, or is materially outperformed by a candidate on held-out samples. Define goals and comparison methods before running the candidate. No new architecture should be selected from p100–p102 alone.

### Is further data recovery worth the effort?

Yes for one bounded exact-record attempt because pairing/channel uncertainty can invalidate the current evaluation and the documented filtered-row route is relatively small if available. Stop after that attempt if service access remains blocked or the record lacks sufficient verification metadata. Then source a small, fully documented alternative sample set rather than spending open-ended effort on a large archive.

## 8. Risks and limitations

- Even an exact Hugging Face record match can establish content and pairing without proving channel labels, CRS, affine transform, dates or original resampling method if those fields are absent.
- A clear TIFF's target grid does not supply the missing cloudy raster's georeferencing.
- Same-season pairing does not establish contemporaneous acquisition; temporal and atmospheric changes may remain in metrics.
- Existing three-patch scores are whole-image results without a trustworthy cloud mask and cannot be described as cloud-only performance.
- The architecture audit does not deserialize the exact historical full Keras graph from HDF5 because no `model_config` is stored; it does verify weights and compare an assembled core.
- A geospatial preprocessing test on synthetic data verifies software behavior, not real-scene registration or sensor processing.
- Output clipping's negligible target-metric change is sample-specific and should remain an explicit export policy, not a learned correction.

## 9. Recommended immediate next action

Perform a single, strictly size-limited recovery attempt for the exact p100–p102 cloudy/target rows, preferably by the documented Hugging Face filter endpoint. First verify response IDs and response size; stop if the endpoint cannot provide the exact rows within the limit. Compare returned optical arrays elementwise with the local arrays and record hashes and schema metadata in a new provenance manifest. Do not overwrite existing files or run target-guided transformations.

If successful, use the verified source plus any available cloudy GeoTIFF metadata for one input-contract and grid audit, then freeze the evaluation contract. If unsuccessful, mark the existing three-patch results provisional and assemble a small new source-verified sample set. Only then run the independent fixed-checkpoint evaluation. No model or postprocessing change is recommended before those gates pass.

