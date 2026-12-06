# Spatial Resolution, Resampling and Alignment Audit

**Scope:** read-only audit of the released SEN12MS-CR preparation evidence, the locally recovered spring patches p100–p102, and this project's raster, preprocessing and application-service behavior. No production code, source arrays, checkpoints or predictions were changed.

## Executive findings

- Sentinel-2's 13 optical bands originate at 10 m, 20 m or 60 m ground sampling distances. The released SEN12MS-CR patches are represented on a common 10 m grid: 256 × 256 pixels cover 2.56 km × 2.56 km. Dataset and project documentation describe paired observations as co-registered, and the released clear targets inspected here have 10 m pixels.
- The exact algorithm used by the SEN12MS-CR release to resample the 20 m and 60 m bands was **not established**. The original DSen2-CR runtime loader reads raster bands and normalizes values; it does not perform the spatial reprojection/resampling that would establish that upstream method. The unpacking notebook is an archive/download and naming utility, not the complete dataset-generation procedure.
- Each local target `.npy` for p100, p101 and p102 matches its named target GeoTIFF pixel-for-pixel after the layout conversion. The target TIFFs have 13 bands, 256 × 256 dimensions, EPSG:32737, 10 m pixels, and no band descriptions.
- The local cloudy arrays are `(256, 256, 13)` `int16`, but have no CRS, affine transform, per-channel labels or embedded source identity. The corresponding cloudy GeoTIFFs are absent. Therefore, equal array dimensions do **not** prove that cloudy and target pixel grids, band mapping or record pairing match.
- The current core pipeline genuinely reprojects each separately supplied single-band image raster and the categorical mask onto a reference grid. It compares output grid metadata after that operation. The app validator requires 13 ordered single-band rasters, a reference raster, explicit band labels and an explicit mask; it does not infer band identity from TIFF metadata. A multiband upload adapter and mask-free app pipeline are not implemented.
- Resampling, low native resolution and possible grid mismatch are plausible contributors to some spatial or spectral errors, but the missing cloudy source raster and unverified cloudy provenance prevent attribution of the observed cyan edge streak, negative bias or other artifacts to them.

## A. Original dataset and band-resolution findings

### Native Sentinel-2 sampling

| Native ground sampling distance | Optical bands |
|---|---|
| 10 m | B02, B03, B04, B08 |
| 20 m | B05, B06, B07, B8A, B11, B12 |
| 60 m | B01, B09, B10 |

The 10/20/60 m groupings are the Sentinel-2 band specifications provided in the project task and are consistent with Sentinel-2 mission documentation. A 13-channel model tensor on a common grid cannot preserve the original independent pixel spacing of all bands: the coarser bands must be resampled onto the chosen grid at some stage.

### What is established for SEN12MS-CR

The SEN12MS-CR project describes its release as paired, co-registered cloudy and cloud-free optical observations, together with SAR. The original paper describes orthorectified/georeferenced observations and reports a 10 m ground sampling distance for its image patches. The release is therefore prepared on a common patch grid before or as it is distributed; its 256 × 256 patches represent a 10 m grid in the local clear-target files inspected here.

The original DSen2-CR repository notes that the published data release was reprocessed into UTM to support co-registration with labels/segmentation data; it distinguishes this from the earlier WGS84 study data. Its `Code/tools/dataIO.py` reads raster arrays in their stored order and applies radiometric normalization. It does not call Rasterio/GDAL reprojection to resample 20 m or 60 m bands during model input loading. The `Data/unpack_dataset.ipynb` notebook downloads/unpacks and renames the released archives; it does not establish the original band-resampling algorithm.

| Question | Finding | Evidence strength |
|---|---|---|
| Common release grid | 10 m common grid is supported by the SEN12MS-CR descriptions and the inspected clear-target GeoTIFF metadata. | Verified for local clear targets; supported for dataset release |
| Reference band/grid used upstream | The exact reference band or grid-construction rule was not found in the available release documentation or original DSen2-CR runtime loader. | Unknown |
| How 20 m and 60 m bands were upsampled | Upsampling must have occurred before the distributed 13-band patches were stored on a common 256 × 256 grid, but the exact processing step is not identified in the inspected materials. | Strongly implied by common-grid data; method unknown |
| Interpolation method | No authoritative evidence found for nearest, bilinear, cubic, or another method for the original SEN12MS-CR release. | Unknown |
| Same preprocessing for cloudy and target imagery | Dataset descriptions state the cloudy and cloud-free optical images are paired/co-registered; an inspected generation script proving identical resampling operations for both was not found. | Dataset-level claim, exact operation sequence unknown |
| All channels share the same footprint in distributed patches | The release is distributed as common-size aligned patches and local target TIFFs have a shared grid. Exact cloudy local raster cannot be inspected. | Supported release-wide; not verified for local cloudy arrays |

Do not substitute facts from **SEN12MS-CR-TS** for the original SEN12MS-CR release. The later CR-TS paper explicitly describes upsampling each observation's bands to 10 m, but that is a distinct dataset version and does not establish the original release's interpolation method.

### Source references

- [SEN12MS-CR project page](https://patricktum.github.io/cloud_removal/) — dataset description and paired/co-registration context.
- [Original SEN12MS-CR paper](https://elib.dlr.de/138015/1/09211498.pdf) — dataset construction and georeferenced, orthorectified observations.
- [Original DSen2-CR repository](https://github.com/ameraner/dsen2-cr) — release and preprocessing context.
- [Original DSen2-CR `dataIO.py`](https://github.com/ameraner/dsen2-cr/blob/main/Code/tools/dataIO.py) — raster reading and normalization behavior; no spatial warp in the loader.
- [Original DSen2-CR unpacking notebook](https://github.com/ameraner/dsen2-cr/blob/main/Data/unpack_dataset.ipynb) — archive retrieval/unpacking and naming, not evidence for the upstream resampling kernel.
- [SEN12MS-CR-TS paper](https://elib.dlr.de/192764/1/SEN12MS-CR-TS_A_Remote-Sensing_Data_Set_for_Multimodal_Multitemporal_Cloud_Removal.pdf) — cited only to distinguish the later dataset's explicit 10 m preparation description from what is documented for SEN12MS-CR.

## B. Recovered sample findings

### Array and raster facts

| Sample | Cloudy array | Target array | Target GeoTIFF |
|---|---|---|---|
| spring / scene 1 / p100 | `(256,256,13)`, `int16` | `(256,256,13)`, `int16` | 13 bands, 256 × 256, EPSG:32737, 10 m pixels |
| spring / scene 1 / p101 | `(256,256,13)`, `int16` | `(256,256,13)`, `int16` | 13 bands, 256 × 256, EPSG:32737, 10 m pixels |
| spring / scene 1 / p102 | `(256,256,13)`, `int16` | `(256,256,13)`, `int16` | 13 bands, 256 × 256, EPSG:32737, 10 m pixels |

The associated SAR arrays are `(256,256,2)` `float32`; they are not inputs to the selected no-SAR model. The target arrays match the named clear GeoTIFF pixel-for-pixel when the TIFF is read as `[C,H,W]` and transposed to `[H,W,C]` (zero differing elements for each sample). This verifies the local target-array decoding against those clear-target TIFFs; it does not independently establish the cloudy record's identity or pairing.

Inspected target grid details:

- CRS: `EPSG:32737`.
- Raster size: width 256, height 256; 13 bands.
- Pixel size: 10 m × 10 m (north-up affine; x step +10 m, y step −10 m).
- p100 affine origin: x `390772.3389928384`, y `8114182.836060452`.
- p101 affine origin: x `392052.3389928384`, y `8114182.836060452`.
- p102 affine origin: x `393332.3389928384`, y `8114182.836060452`.
- All three TIFFs have no band descriptions. Their channel identities are not encoded in these files.

The target files are in the partial clear archive `data/raw/sen12ms-cr/spring/ROIs1158_spring_s2.tar.gz`, under `ROIs1158_spring_s2/s2_1/` with patch-specific names. No matching cloudy GeoTIFF is in the local sample directory or that clear archive. `cloudy.npy` and `cloudy.bin` are unreferenced array payloads with no CRS, affine transform, spatial resolution, or channel labels. Therefore:

- Their 256 × 256 dimensions alone do not prove equal footprint, origin, CRS, orientation or pixel alignment with the target.
- Their 13 channels alone do not prove channel order.
- The project manifest's sample label is not authoritative record-level provenance.
- The target TIFF grid is a known reference grid, not proof of the cloudy raster's original grid.

For exact source identity and grid comparison, the missing evidence is the matching cloudy GeoTIFF (`ROIs1158_spring_s2_cloudy_1_p100.tif`, and analogous p101/p102 members) or a verified source record that includes spatial metadata and content matching the local cloudy arrays. The archive recovery notes identify the official cloudy archive and expected member naming pattern; no matching files have been recovered.

## C. Current project alignment and preprocessing behavior

### Core geospatial aligner

`src/data/geospatial_aligner.py::align_rasters_to_grid()` accepts an ordered list of georeferenced **single-band raster paths**. Each source must have a CRS, valid affine transform, positive dimensions and one band. The target is either a reference raster or a fully specified explicit grid (`target_crs`, `target_transform`, `target_width`, `target_height`). Every input is individually reprojected with `rasterio.warp.reproject`.

The default image resampling is bilinear; nearest and bilinear are accepted. The list order becomes the output channel order `[C,H,W]`. Metadata describes the target CRS, affine transform, width, height, resolution, source paths, resampling method, destination nodata and channel count. No source band is silently resized based only on array dimensions.

The aligner does not require source rasters to have equal CRS, transform, dimensions, resolution or bounds. This is intentional: proper source georeferencing is used to map each source onto the selected target. Missing CRS, identity/singular/non-finite transforms, multiband inputs, unreadable files and invalid grid configurations fail clearly. Destination cells not covered by valid source data default to NaN; downstream preprocessing rejects non-finite aligned image pixels rather than replacing them silently.

`src/data/resolution_aligner.py` is separate and only resizes a NumPy `[C,H,W]` array. It has no CRS/affine awareness and must not be treated as geospatial alignment.

### Pipeline and masks

`src/preprocessing/pipeline.py::preprocess_sample()` aligns the ordered image-band files and cloud-mask raster separately to the configured reference grid. `src/data/cloud_mask.py::align_cloud_mask()` delegates geographic warping to the core aligner using nearest-neighbor only, as masks are categorical. The pipeline then compares image and mask target metadata (`crs`, `transform`, `width`, `height`, and `resolution`) and array dimensions. Since both are aligned to the same reference first, this confirms a common output grid by construction; it does not establish that the original cloudy source grid matched the target before reprojection.

Image source nodata is taken from raster metadata or an explicit override; uncovered pixels remain destination nodata (NaN by default) and are rejected if non-finite. Mask source/destination nodata behavior is explicit: the caller must choose whether nodata is rejected or mapped to a cloudy/clear class. The pipeline requires an explicit cloud-mask file, even though the selected no-SAR model itself does not consume the mask.

### Raster loader and app services

`src/data/image_loader.py::load_raster_image()` reads a multiband raster in file band order or a configured 1-based selection and returns `[C,H,W]` plus source metadata. It does not reproject or alter the native grid. `band_dimensions` repeats the GeoTIFF dataset dimensions for the selected bands; it does not reveal each Sentinel-2 band’s original native sampling if those bands were already stacked/resampled upstream.

`src/app_services/validation.py` inspects CRS, transform, dimensions, band count, dtypes and nodata. It rejects missing CRS and identity/non-finite transforms. It requires exactly 13 separate single-band rasters, the canonical band-label sequence, a reference raster, an explicit single-band cloud mask and the DSen2-CR normalization profile. It does not compare source bounds, resolutions or transforms for equality; different source grids are allowed because the aligner reprojects them. It does not verify the semantic identity of each path from TIFF band descriptions or contents. The caller-provided `band_names` sequence is a declaration, not independent evidence that those files contain those bands.

`src/app_services/inference_service.py` invokes that validator, then the existing preprocessing and inference adapter. `src/app_services/export_service.py` writes the reconstruction on the target grid metadata carried through preprocessing. `src/app_services/evaluation_service.py` returns global metrics without a trustworthy mask and optional cloud/clear regional metrics only when a matched binary mask is explicitly supplied.

The minimal `app.py` upload shell currently describes separate ordered band files, a reference raster and a mask. The widgets are not a complete connected upload-to-inference workflow. A multiband GeoTIFF adapter is not implemented. No-mask preprocessing is also not supported in this application path; the system must not invent a mask.

### Validation matrix

| Property | Current behavior | Can incompatible inputs slip through? |
|---|---|---|
| CRS | Required for each source/reference/mask; each source is reprojected to target CRS. | A wrong but syntactically valid CRS declaration cannot be detected from metadata alone. |
| Affine transform | Required and checked for finite, non-identity, non-singular values. | A plausible but incorrect transform can pass. |
| Width / height | Source sizes may differ; output dimensions come from reference/explicit grid. | Equal dimensions do not imply same geographic grid; valid metadata drives warp. |
| Pixel resolution | Source resolutions need not match; each is reprojected. | The app does not enforce 10 m or a prescribed target resolution. The chosen reference controls it. |
| Bounds / coverage | Reproject maps geospatial footprints; uncovered output is nodata/NaN and image preprocessing rejects non-finite values. | A wrongly placed yet overlapping source could produce plausible partial coverage; metadata itself is trusted. |
| Pixel alignment | Enforced for aligned outputs because all share the same target transform and dimensions. | Original source grids are not asserted equal, only transformed. False source georeferencing remains undetectable. |
| Band order | Ordered paths preserve order; app checks supplied labels equal DSen2-CR sequence. | Labels are caller assertions; no content or band-description verification is performed. |
| Nodata | Explicit source handling; destination nodata is visible; mask nodata mapping/rejection is explicit. | Misdeclared nodata metadata can still cause valid values to be excluded or invalid cells to be treated as data. |
| Resampling | Image default bilinear, configurable nearest/bilinear; masks nearest only. | Method is explicit in config/metadata, but correctness of the upstream dataset's original method is unknown. |

## D. Could resolution or alignment explain the observed reconstruction artifacts?

### Plausible mechanisms

1. **Coarser native bands carry less spatial detail.** The 20 m and 60 m bands cannot contain the same fine spatial information as 10 m bands. Upsampling to a 10 m grid creates more samples, not new native detail. This can contribute to softer edges or cross-band texture differences and may affect a model that consumes all channels.
2. **Resampling modifies values and edges.** Bilinear or another continuous-data interpolation can smooth transitions; nearest can preserve original values but produce blockier patterns. The original SEN12MS-CR kernel is unknown, so the effect relative to the pretrained model's training inputs is not quantifiable here.
3. **Band misregistration can create color artifacts.** If channel grids are offset or transformed incorrectly, edges from different bands can disagree and appear as color fringing/streaks. Current app preprocessing can align correctly georeferenced sources, but the current recovered cloudy arrays have no metadata with which to test this condition.
4. **Cloudy/target misalignment inflates pixelwise error.** A small spatial shift can create large errors around high-contrast boundaries even if the imagery is otherwise similar. The clear-target arrays are verified against their TIFF grids; cloudy source grid and record pairing remain unverified.

### What the evidence does and does not support

The common-grid nature of the release and the 10 m target grids are established for the local clear targets. The local cloudy inputs cannot be checked against those grids because their source TIFFs and metadata are missing. Therefore spatial mismatch is a real unresolved risk, but it is **not demonstrated** as the cause of the cyan/blue vertical streak, negative overall prediction bias, band-dependent errors, or spatially varying residuals.

Similar artifacts in both Carl and Plain checkpoints are consistent with a shared input/grid issue, a shared model limitation, or a property of the target/pair. They do not isolate resolution or resampling as the cause. Likewise, output metric differences cannot distinguish a band-resolution issue from channel order, sample pairing, temporal change, model error or normalization without better provenance.

No target image was used to adjust predictions in this audit.

## E. Conclusions and next evidence needed

The current **new-raster** geospatial pipeline is designed to handle source bands that differ in resolution, CRS, affine transform and dimensions, provided each source carries correct geospatial metadata. It reprojects them to a caller-selected reference grid. The recovered `.npy` cloudy sample cannot be fed through that path as a geospatial source because it contains no CRS or affine transform, and the matching cloudy TIFF is missing. The local target grids are well characterized, but the cloudy-to-target spatial relationship is not.

To resolve the remaining uncertainty, recover the matching cloudy GeoTIFFs (or a verified source record with equivalent CRS/transform and content), then record for each: identity, channel descriptions/tags, CRS, affine transform, dimensions, pixel size, bounds, nodata and decoded pixel equality with the local cloudy arrays. Also obtain an authoritative SEN12MS-CR preparation record specifying the source reference grid and resampling kernel for 20 m/60 m bands. Until then, do not attribute the observed streak or negative bias to resampling, and do not call the local cloudy/target pair spatially verified.

## Inspected project files

- `src/data/geospatial_aligner.py` — geospatial reprojection onto an explicit or reference grid.
- `src/data/resolution_aligner.py` — array resizing only.
- `src/data/image_loader.py` — multiband raster reader and metadata.
- `src/data/cloud_mask.py` — mask loading, nearest-neighbor alignment, nodata handling and paired patch extraction.
- `src/preprocessing/pipeline.py` — single-sample grid alignment, validation, normalization and patching.
- `src/app_services/validation.py` — application input checks and metadata inspection.
- `src/app_services/inference_service.py` — validation/preprocessing/inference service calls.
- `src/app_services/export_service.py` — reconstruction export using carried target-grid metadata.
- `src/app_services/evaluation_service.py` — global and optional mask-region metrics.
- `app.py` — minimal, not-yet-connected upload shell.
- `docs/DATA_RECOVERY_NOTES.md` and `docs/IMPROVEMENT_BACKLOG.md` — local recovery evidence and outstanding provenance risks.

