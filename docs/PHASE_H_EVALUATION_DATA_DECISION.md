# Phase H — Evaluation Data Decision

**Decision:** Outcome A — recommend one bounded WHUS2-CR test-pair acquisition as a pilot, subject to preserving the qualifications below. No data was downloaded for this assessment.

## Existing evaluation basis and limitations

The current local p100–p102 sample set is useful for debugging the software path, but does not establish scientifically reliable reconstruction accuracy:

- The cloud-free arrays match their named clear GeoTIFFs, while the cloudy arrays still lack independently verified source-record identity and cloudy-to-target pairing.
- The arrays have 13 channels, but do not carry channel labels. The expected DSen2 sequence (B01, B02, B03, B04, B05, B06, B07, B08, B8A, B09, B10, B11, B12) has not been independently tied to these cloudy payloads.
- The p100 clear reference has a 10 m EPSG:32737 grid. Matching cloudy GeoTIFFs are unavailable, so cloudy grid compatibility is unverified.
- No trustworthy per-pixel cloud/shadow mask is available. The existing scores are whole-image comparisons, not cloud-region results.
- p100–p102 are adjacent patches from one scene, so they are not independent scene-level validation.

The established official SEN12MS-CR MediaTUM path remains scientifically preferable in provenance, but the reviewed access options did not provide individual TIFF retrieval. The three-season, six optical-archive route in the earlier assessment totaled approximately 201.15 GB; this Phase H decision does not repeat that access investigation.

The existing diagnostic CSVs reinforce why a new source is needed, but do not remove these data limitations. For example, the CARL checkpoint's whole-image MAE on p100–p102 was approximately 421.50, 392.50, and 408.16 in the reported input units. Those values are conditional on the unverified cloudy inputs and pairings and are not benchmark claims. The diagnostics also report negative prediction bias and an edge artifact, with no trustworthy mask for cloud-only scoring.

## Alternatives assessed

At most two alternatives were considered.

| Dataset | Pair/sample access | Bands and geospatial evidence | License and fit | Decision |
|---|---|---|---|---|
| **WHUS2-CR** | The authors' Zenodo record exposes individual Sentinel-2 product ZIP files. The published first test pair lists one clear product (785.2 MB) and one cloudy product (752.4 MB), around **1,537.6 MB (~1.54 GB decimal)** combined, plus a small `filenos.xlsx` index (211.7 kB). This is a bounded pair download rather than the full ~49.8 GB release. Product identifiers refer to the same tile, `T37UCQ`; the listed acquisitions are 2015-08-26 and 2015-09-05. The authors report 28 train and 8 test pairs. | The authors' source code identifies each band by Sentinel-2 band ID and separates 10 m, 20 m, and 60 m bands. The paper documents the native resolutions. The source SAFE products should retain per-band raster/geospatial metadata, allowing CRS, transforms and grids to be checked after acquisition. The authors' derived-resolution TIFFs are not preferred for the pilot because their construction may not retain georeferencing. The authors' stacking order is grouped by resolution, so it must be explicitly remapped by band ID to the DSen2 sequence; positional assumptions are unsafe. | Zenodo lists CC BY 4.0. It has 13 Sentinel-2 optical bands and therefore a plausible no-SAR adaptation path after explicit band mapping, grid alignment, and verification of quantification/scaling metadata. **Important limitation:** the paper says the real cloudy/clear test pairs are ten days apart and that real test targets cannot reliably measure spectral preservation because land cover may change; it uses synthetic cloud corruption for quantitative spectral evaluation. Thus this pilot can assess end-to-end operation and conditional real-pair differences, but not isolate model reconstruction error from temporal change. No trustworthy pixel cloud mask was established in the reviewed material. | **Recommended bounded pilot.** Acquire only the named test pair and tiny index, then verify source metadata before processing. Do not call the result a validated accuracy benchmark. |
| **WHUS2-CRv** | The inspected Zenodo validation/test record is offered as multipart archives (test about 11.7 GB; validation about 11.1 GB; record about 22.7 GB), not an individual pair-level download in the reviewed file listing. | The project describes real paired Sentinel-2A cloudy/clear data. The inspected access listing did not make an individual record and its exact metadata convenient to isolate at small size for this step. A DSen2 input adapter would still need explicit band mapping and geospatial/scaling checks. | Zenodo record lists CC BY 4.0. It may be useful later, but its currently documented download granularity is substantially larger than a single WHUS2-CR pair. | Not selected. It is less practical for the initial bounded acquisition. |

## Recommended acquisition scope and protocol

Proceed, if approved as a separate acquisition action, with **only WHUS2-CR's published test pair 1**:

- Clear product: `S2A_MSIL1C_20150826T084006_N0204_R064_T37UCQ_20150826T084003.zip` (listed 785.2 MB).
- Cloudy product: `S2A_MSIL1C_20150905T083736_N0204_R064_T37UCQ_20150905T084002.zip` (listed 752.4 MB).
- Pair index: `filenos.xlsx` (listed 211.7 kB), if needed to identify the published test crops.
- Source: [WHUS2-CR Zenodo record](https://zenodo.org/records/6908175).

Preserve the downloaded files unchanged outside Git, record retrieval time and source URLs, and verify the published checksums. Before inference, inspect the original SAFE metadata and per-band JP2s; map band IDs explicitly to DSen2 order; verify the clear/cloudy CRS, transform, footprints, dimensions and acquisition metadata; select the test crop through the authors' index; and document any resampling to a common grid. Confirm radiometric quantification from source metadata rather than assuming the SEN12MS-CR scale. Do not use the paper's grouped band positions as if they were DSen2 channel positions.

The pair's ten-day acquisition gap is a material confound for pixelwise MAE/RMSE/PSNR. Report such scores as conditional real-pair comparisons alongside visual inspection and source-grid checks. Do not claim that changes in those metrics measure only cloud removal. Cloud-region metrics remain unavailable unless a source-matched, trustworthy pixel mask is obtained.

This is a **one-pair pilot**, not a basis for generalization claims. If the pair validates operationally, a later decision can expand to a small number of distinct test scenes. No acquisition is authorized or performed by this report.

## Evidence and references

- [WHUS2-CR dataset record and individual files, Zenodo](https://zenodo.org/records/6908175) — file names, sizes, test/train collection, and CC BY 4.0 license.
- [Li et al., WHUS2-CR paper](https://www.mdpi.com/2072-4292/13/1/157) — dataset construction, pair timing, band/resolution information, and the warning about temporal changes in real cloudy/clear test comparisons.
- [WHUS2-CR authors' code](https://github.com/Neooolee/WHUS2-CR) and [band-fusion source](https://raw.githubusercontent.com/Neooolee/WHUS2-CR/master/fuseimg.py) — source-band identity and resolution-grouped stacking convention.
- [WHUS2-CRv validation/test Zenodo record](https://zenodo.org/records/8035349) and [authors' repository](https://github.com/Neooolee/WHUS2-CRv) — multipart access granularity and project description.
- Local prior evidence: `docs/PHASE_F_EVALUATION_DATA_ACQUISITION.md`, `docs/OFFICIAL_DATASET_ACCESS_ASSESSMENT.md`, `docs/DATA_RECOVERY_NOTES.md`, `docs/CLOUDY_INPUT_PROVENANCE_AUDIT.md`, `docs/RECONSTRUCTION_DIAGNOSTIC_REPORT.md`, `docs/ROOT_CAUSE_AND_IMPROVEMENT_ROADMAP.md`, and the CSVs in `outputs/reconstruction_diagnostics/`.

## Confidence and unresolved points

The cited dataset record and paper support the availability, pair designation, listed product IDs, approximate download sizes, license, band family, and temporal-gap caveat. The actual rasters have **not** been downloaded or inspected in this project. Therefore exact CRS/grid agreement, source checksums, radiometric scaling details, crop-to-pair mapping, and whether any suitable pixel-level mask accompanies the source remain to be verified after acquisition. These are acceptance checks, not assumed facts.
