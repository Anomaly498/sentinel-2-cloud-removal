# WHUS2-CR Product Inspection Report

**Date of inspection:** 2026-12-06  
**Scope:** Read-only inspection of two extracted Sentinel-2A Level-1C SAFE products from WHUS2-CR and the `filenos.xlsx` patch index, plus compatibility assessment against the pretrained no-SAR DSen2-CR pipeline in `C:\collegeProject\Sentinel2-Cloud-Removal`. No SAFE files, workbooks, SEN12MS-CR samples, checkpoints, or outputs were modified; no preprocessing, resampling, mask generation, or inference was executed.

---

## 1. Executive Summary

- **Actual input locations:** The literal path `C:\S2DATA` does **not** exist on disk. The extracted dataset directory is located at `C:\Users\Rahul\Downloads\S2DATA\`, which contains both expected Sentinel-2A Level-1C `.SAFE` products intact. The patch index exists at `C:\Users\Rahul\Downloads\filenos.xlsx` (211,706 bytes).
- **Product completeness & metadata:** Both products are Sentinel-2A `Level-1C` (`S2MSI1C`) acquisitions on orbit `R064` (`DESCENDING`), tile `T37UCQ`, Processing Baseline `02.04`, in `EPSG:32637` (`WGS84 / UTM zone 37N`). Both contain all 13 single-band optical JPEG2000 rasters (`B01`–`B12`, `B8A`) at native 10 m (`10980×10980`), 20 m (`5490×5490`), and 60 m (`1830×1830`) resolutions, plus `TCI.jp2` and `PVI.jp2`.
- **Empty `AUX_DATA` and `FORMAT_CORRECTNESS_FLAG`:** Both root and granule `AUX_DATA` folders are empty. Both `MTD_MSIL1C.xml` files set `FORMAT_CORRECTNESS_FLAG` to `FAILED` solely because `QI_DATA/FORMAT_CORRECTNESS.xml` records `id="Ecmwf"` (`status="FAILED"`), matching `ECMWF_DATA_REF = S2__OPER_AUX_ECMWFD_FAKE_19800101T000000_V19800101T000000_19800101T000000`. All other quality flags (`GENERAL`, `GEOMETRIC`, `RADIOMETRIC`, `SENSOR`) are `PASSED`. Empty `AUX_DATA` does not impede reading Level-1C optical bands or applying TOA reflectance quantification (`QUANTIFICATION_VALUE = 10000`).
- **Cloud & quality masks:** Neither product includes a 10 m pixel-level cloud/shadow raster mask, Sen2Cor `SCL`, or cloud probability raster. Only ESA Level-1C vector GML masks exist in `QI_DATA`. In the cloudy product (`2015-09-05`), `MSK_CLOUDS_B00.gml` contains 82 `OPAQUE` and 43 `CIRRUS` polygons on a 60 m UTM grid (`CLOUDY_PIXEL_PERCENTAGE = 1.8036%`), with no cloud-shadow polygons.
- **`filenos.xlsx` findings:** Read directly from OOXML via Python `zipfile` + `xml.etree.ElementTree` (because `openpyxl` and `pandas` are not installed in `.venv`). The workbook has two sheets (`train`: 13,389 rows; `test`: 3,782 rows) with **only Column `A`**, **no column headers**, and **no coordinates, offsets, patch sizes, or SAFE product pairings**. Rows `1092`–`1922` of `test` list 831 patch paths under `/R064_T37UCQ/<id>.tif` (IDs `1`–`1764`).
- **DSen2-CR compatibility & scientific limits:** Radiometric scaling (`QUANTIFICATION_VALUE = 10000`, no `RADIO_ADD_OFFSET` in Baseline `02.04`) is directly compatible with `preprocess_dsen2_cr_optical` (`clip(0, 10000) / 2000`), and `B10` is present in both products. However, 20 m and 60 m bands must be resampled to the 10 m grid, a tiny bottom-right swath corner contains `0`-valued `NODATA` pixels (`src.nodata = None` in JP2 headers), and the 10-day gap (`2015-08-26` vs `2015-09-05`) introduces measurable atmospheric, solar-angle, and surface differences that confound pixelwise MAE/RMSE/PSNR.
- **Verdict:** **PARTIALLY — preparation is possible but specific information remains unresolved.**

---

## 2. Product Directory Verification

### 2.1 Path Verification

| Expected Path | Observed Status | Actual Path on Disk |
|---|---|---|
| `C:\S2DATA` | **Not found** (`ObjectNotFound`) | `C:\Users\Rahul\Downloads\S2DATA` |
| `...\S2A_MSIL1C_20150826T084006_N0204_R064_T37UCQ_20150826T084003.SAFE` | Found under `Downloads\S2DATA` | `C:\Users\Rahul\Downloads\S2DATA\S2A_MSIL1C_20150826T084006_N0204_R064_T37UCQ_20150826T084003.SAFE` |
| `...\S2A_MSIL1C_20150905T083736_N0204_R064_T37UCQ_20150905T084002.SAFE` | Found under `Downloads\S2DATA` | `C:\Users\Rahul\Downloads\S2DATA\S2A_MSIL1C_20150905T083736_N0204_R064_T37UCQ_20150905T084002.SAFE` |
| `C:\Users\Rahul\Downloads\filenos.xlsx` | Found (211,706 bytes) | `C:\Users\Rahul\Downloads\filenos.xlsx` |

*(Note: `C:\Users\Rahul\Downloads\` also contains the two downloaded `.zip` archives and an un-suffixed folder `S2A_MSIL1C_20150826T084006_N0204_R064_T37UCQ_20150826T084003` outside `S2DATA`.)*

### 2.2 SAFE Structure Comparison

Both products conform to the standard Sentinel-2 Level-1C SAFE layout:

- **Clear product root:** `C:\Users\Rahul\Downloads\S2DATA\S2A_MSIL1C_20150826T084006_N0204_R064_T37UCQ_20150826T084003.SAFE\`
  - Root XML/metadata files: `MTD_MSIL1C.xml` (43,902 B), `manifest.safe` (60,759 B; 101 `dataObject` entries), `INSPIRE.xml` (18,624 B)
  - `AUX_DATA\`: empty (`0` files)
  - `DATASTRIP\DS_EPA__20160930T133348_S20150826T084003\`: `MTD_DS.xml` (18,003,423 B) and empty `QI_DATA\`
  - `GRANULE\L1C_T37UCQ_A000919_20150826T084003\`:
    - `MTD_TL.xml` (551,189 B)
    - `AUX_DATA\`: empty (`0` files)
    - `IMG_DATA\`: 13 spectral `.jp2` files (`T37UCQ_20150826T084006_B01.jp2` through `B12.jp2`, `B8A.jp2`) + `T37UCQ_20150826T084006_TCI.jp2` (135,497,712 B)
    - `QI_DATA\`: `FORMAT_CORRECTNESS.xml` (24,340 B), `T37UCQ_20150826T084006_PVI.jp2` (166,107 B), `MSK_CLOUDS_B00.gml` (428 B), 65 band-level `MSK_{DEFECT,DETFOO,NODATA,SATURA,TECQUA}_B*.gml` files, and 13 `S2A_OPER_MSK_TECQUA_EPA__20160930T133348_A000919_T37UCQ_B*_MSIL1C.gfs` sidecars (465 B each)
  - `HTML\` (6 preview/stylesheet assets) and `rep_info\S2_User_Product_Level-1C_Metadata.xsd` (1,125 B)

- **Cloudy product root:** `C:\Users\Rahul\Downloads\S2DATA\S2A_MSIL1C_20150905T083736_N0204_R064_T37UCQ_20150905T084002.SAFE\`
  - Root XML/metadata files: `MTD_MSIL1C.xml` (44,204 B), `manifest.safe` (52,834 B; 88 `dataObject` entries), `INSPIRE.xml` (18,628 B)
  - `AUX_DATA\`: empty (`0` files)
  - `DATASTRIP\DS_EPA__20161012T095728_S20150905T084002\`: `MTD_DS.xml` (19,400,666 B) and empty `QI_DATA\`
  - `GRANULE\L1C_T37UCQ_A001062_20150905T084002\`:
    - `MTD_TL.xml` (551,026 B)
    - `AUX_DATA\`: empty (`0` files)
    - `IMG_DATA\`: 13 spectral `.jp2` files (`T37UCQ_20150905T083736_B01.jp2` through `B12.jp2`, `B8A.jp2`) + `T37UCQ_20150905T083736_TCI.jp2` (127,893,837 B)
    - `QI_DATA\`: `FORMAT_CORRECTNESS.xml` (24,306 B), `T37UCQ_20150905T083736_PVI.jp2` (165,416 B), `MSK_CLOUDS_B00.gml` (178,157 B), and 65 band-level `MSK_{DEFECT,DETFOO,NODATA,SATURA,TECQUA}_B*.gml` files (no `.gfs` sidecars)
  - `HTML\` (6 assets) and `rep_info\S2_User_Product_Level-1C_Metadata.xsd` (1,125 B)

### 2.3 Impact of Empty `AUX_DATA`

In both products, `AUX_DATA` at the product root and inside `GRANULE/*/AUX_DATA` is empty. This does **not** corrupt or prevent essential Level-1C inspection or DSen2-CR input preparation:

- All 13 optical bands are already calibrated to scaled Top-of-Atmosphere (TOA) reflectance (`uint16`) and carry complete embedded GeoJP2 CRS/transform headers alongside `QUANTIFICATION_VALUE = 10000` in `MTD_MSIL1C.xml`.
- `MTD_MSIL1C.xml` explicitly logs `ECMWF_DATA_REF = S2__OPER_AUX_ECMWFD_FAKE_19800101T000000_V19800101T000000_19800101T000000` in both products, and `QI_DATA/FORMAT_CORRECTNESS.xml` records `id="Ecmwf"`, `name="ECMWF data conformity and completeness check  "`, `status="FAILED"`, which flips `FORMAT_CORRECTNESS_FLAG` to `FAILED`.
- Thus, empty `AUX_DATA` only means ECMWF meteorological fields (e.g., water vapor, ozone, surface pressure used if running Level-2A atmospheric correction) are absent, which is not required for Level-1C DSen2-CR evaluation.

---

## 3. Product Metadata Comparison

Values below were read directly from `MTD_MSIL1C.xml`, `GRANULE/*/MTD_TL.xml`, `QI_DATA/FORMAT_CORRECTNESS.xml`, and `rasterio` inspection of the `.jp2` headers.

| Metadata Field | Clear Reference (2015-08-26) | Cloudy Image (2015-09-05) |
|---|---|---|
| `PRODUCT_URI` | `S2A_MSIL1C_20150826T084006_N0204_R064_T37UCQ_20150826T084003.SAFE` | `S2A_MSIL1C_20150905T083736_N0204_R064_T37UCQ_20150905T084002.SAFE` |
| `SPACECRAFT_NAME` | `Sentinel-2A` | `Sentinel-2A` |
| `PROCESSING_LEVEL` / `PRODUCT_TYPE` | `Level-1C` / `S2MSI1C` | `Level-1C` / `S2MSI1C` |
| `PROCESSING_BASELINE` | `02.04` | `02.04` |
| `PRODUCT_START_TIME` / `DATATAKE_SENSING_START` | `2015-08-26T08:40:06.027Z` | `2015-09-05T08:37:36.027Z` |
| `SENSING_TIME` (`MTD_TL.xml`) | `2015-08-26T08:40:03.461Z` | `2015-09-05T08:40:02.378Z` |
| `GENERATION_TIME` (`MTD_MSIL1C.xml`) | `2015-08-26T08:40:03.000000Z` | `2015-09-05T08:40:02.000000Z` |
| `SENSING_ORBIT_NUMBER` / `DIRECTION` | `64` / `DESCENDING` (`DATATAKE_TYPE`: `INS-NOBS`) | `64` / `DESCENDING` (`DATATAKE_TYPE`: `INS-NOBS`) |
| Tile Identifier | `T37UCQ` | `T37UCQ` |
| `granuleIdentifier` (`MTD_MSIL1C.xml`) | `S2A_OPER_MSI_L1C_TL_EPA__20160930T133348_A000919_T37UCQ_N02.04` | `S2A_OPER_MSI_L1C_TL_EPA__20161012T095728_A001062_T37UCQ_N02.04` |
| `datastripIdentifier` (`MTD_MSIL1C.xml`) | `S2A_OPER_MSI_L1C_DS_EPA__20160930T133348_S20150826T084003_N02.04` | `S2A_OPER_MSI_L1C_DS_EPA__20161012T095728_S20150905T084002_N02.04` |
| `HORIZONTAL_CS_NAME` / `CODE` | `WGS84 / UTM zone 37N` / `EPSG:32637` | `WGS84 / UTM zone 37N` / `EPSG:32637` |
| UTM `BoundingBox` (`rasterio`) | `left=300000.0, bottom=5390220.0, right=409800.0, top=5500020.0` | `left=300000.0, bottom=5390220.0, right=409800.0, top=5500020.0` |
| `Product_Footprint` (`EXT_POS_LIST`, lat lon pairs) | `(48.6725, 37.7748) ... (48.6330, 36.2854) (49.6196, 36.2309) (49.6460, 37.7505)` | `(48.6905, 37.7743) ... (48.6330, 36.2854) (49.6196, 36.2309) (49.6460, 37.7505)` |
| Grid Sizes (`MTD_TL.xml`) | 10 m: `10980×10980`; 20 m: `5490×5490`; 60 m: `1830×1830` | 10 m: `10980×10980`; 20 m: `5490×5490`; 60 m: `1830×1830` |
| Affine Transforms (`rasterio` / `Geoposition`) | 10 m: `(10, 0, 300000, 0, -10, 5500020)`<br>20 m: `(20, 0, 300000, 0, -20, 5500020)`<br>60 m: `(60, 0, 300000, 0, -60, 5500020)` | 10 m: `(10, 0, 300000, 0, -10, 5500020)`<br>20 m: `(20, 0, 300000, 0, -20, 5500020)`<br>60 m: `(60, 0, 300000, 0, -60, 5500020)` |
| `QUANTIFICATION_VALUE` | `10000` (`unit="none"`) | `10000` (`unit="none"`) |
| `RADIO_ADD_OFFSET` | Absent (Baseline `02.04` uses zero offset) | Absent (Baseline `02.04` uses zero offset) |
| Earth–Sun Distance Factor `U` | `0.977943260496573` | `0.982387522285219` |
| `Mean_Sun_Angle` (`ZENITH` / `AZIMUTH`) | `39.9177°` / `161.6581°` | `43.2900°` / `163.8646°` |
| `SPECIAL_VALUES` (`MTD_MSIL1C.xml`) | `NODATA = 0`, `SATURATED = 65535` | `NODATA = 0`, `SATURATED = 65535` |
| Rasterio `nodata` header | `None` on all 13 bands + `TCI` + `PVI` | `None` on all 13 bands + `TCI` + `PVI` |
| `Cloud_Coverage_Assessment` / `CLOUDY_PIXEL_PERCENTAGE` | `0.0` / `0` | `1.8036` / `1.8036` |
| `DEGRADED_ANC_DATA_PERCENTAGE` / `DEGRADED_MSI_DATA_PERCENTAGE` | `0` / `0` | `0` / `0` |
| Quality Flags (`MTD_MSIL1C.xml`) | `FORMAT_CORRECTNESS_FLAG`: `FAILED` (`Ecmwf` only); `GENERAL`, `GEOMETRIC`, `RADIOMETRIC`, `SENSOR`: `PASSED` | `FORMAT_CORRECTNESS_FLAG`: `FAILED` (`Ecmwf` only); `GENERAL`, `GEOMETRIC`, `RADIOMETRIC`, `SENSOR`: `PASSED` |

*(Note: `INSPIRE.xml` bounding-box tags `<westBoundLongitude>` etc. are empty strings in both products; exact footprints reside in `MTD_MSIL1C.xml` `<EXT_POS_LIST>` and the UTM JP2 headers.)*

---

## 4. 13-Band Availability and Resolution Table

All 13 optical bands (`uint16`, single-band `JP2OpenJPEG`, `EPSG:32637`) are present in `GRANULE/*/IMG_DATA/` in both products.

| Band ID | Native Res. | Dimensions (H×W) | Clear Filename (`L1C_T37UCQ_A000919_20150826T084003/IMG_DATA/`) | Clear Min / Max / p50 / Zeros | Cloudy Filename (`L1C_T37UCQ_A001062_20150905T084002/IMG_DATA/`) | Cloudy Min / Max / p50 / Zeros | Available in Both |
|---|---|---|---|---|---|---|---|
| `B01` | 60 m | `1830×1830` | `T37UCQ_20150826T084006_B01.jp2` | 0 / 4341 / 1186 / 74 | `T37UCQ_20150905T083736_B01.jp2` | 0 / 6687 / 1594 / 450 | Yes |
| `B02` | 10 m | `10980×10980` | `T37UCQ_20150826T084006_B02.jp2` | 0 / 22367 / 966 / 4377 | `T37UCQ_20150905T083736_B02.jp2` | 0 / 11045 / 1325 / 21634 | Yes |
| `B03` | 10 m | `10980×10980` | `T37UCQ_20150826T084006_B03.jp2` | 0 / 22104 / 897 / 3423 | `T37UCQ_20150905T083736_B03.jp2` | 0 / 15078 / 1139 / 19463 | Yes |
| `B04` | 10 m | `10980×10980` | `T37UCQ_20150826T084006_B04.jp2` | 0 / 25513 / 822 / 2626 | `T37UCQ_20150905T083736_B04.jp2` | 0 / 22420 / 1070 / 17426 | Yes |
| `B05` | 20 m | `5490×5490` | `T37UCQ_20150826T084006_B05.jp2` | 0 / 22984 / 1116 / 699 | `T37UCQ_20150905T083736_B05.jp2` | 0 / 14120 / 1203 / 4356 | Yes |
| `B06` | 20 m | `5490×5490` | `T37UCQ_20150826T084006_B06.jp2` | 0 / 22377 / 1755 / 574 | `T37UCQ_20150905T083736_B06.jp2` | 0 / 15738 / 1695 / 4104 | Yes |
| `B07` | 20 m | `5490×5490` | `T37UCQ_20150826T084006_B07.jp2` | 0 / 26273 / 1990 / 429 | `T37UCQ_20150905T083736_B07.jp2` | 0 / 16363 / 1950 / 3816 | Yes |
| `B08` | 10 m | `10980×10980` | `T37UCQ_20150826T084006_B08.jp2` | 0 / 25176 / 1991 / 3881 | `T37UCQ_20150905T083736_B08.jp2` | 0 / 23278 / 1852 / 20499 | Yes |
| `B8A` | 20 m | `5490×5490` | `T37UCQ_20150826T084006_B8A.jp2` | 0 / 21480 / 2221 / 344 | `T37UCQ_20150905T083736_B8A.jp2` | 0 / 21473 / 2183 / 3488 | Yes |
| `B09` | 60 m | `1830×1830` | `T37UCQ_20150826T084006_B09.jp2` | 0 / 2642 / 957 / 52 | `T37UCQ_20150905T083736_B09.jp2` | 0 / 4636 / 424 / 437 | Yes |
| `B10` | 60 m | `1830×1830` | `T37UCQ_20150826T084006_B10.jp2` | 0 / 55 / 14 / 52 | `T37UCQ_20150905T083736_B10.jp2` | 0 / 381 / 12 / 437 | Yes |
| `B11` | 20 m | `5490×5490` | `T37UCQ_20150826T084006_B11.jp2` | 0 / 17648 / 1878 / 92 | `T37UCQ_20150905T083736_B11.jp2` | 0 / 17316 / 2034 / 2462 | Yes |
| `B12` | 20 m | `5490×5490` | `T37UCQ_20150826T084006_B12.jp2` | 0 / 18822 / 1232 / 16 | `T37UCQ_20150905T083736_B12.jp2` | 0 / 18503 / 1336 / 1942 | Yes |

Additional non-model visual rasters present:
- `TCI.jp2` (`IMG_DATA`, 3-band `uint8`, 10 m, `10980×10980`) in both products.
- `PVI.jp2` (`QI_DATA`, 3-band `uint8`, 320 m, `343×343`, bounds `300000..409760 E`, `5390260..5500020 N`) in both products.

Across all 26 spectral bands, **zero pixels** equal `65535` (`SATURATED`), and fewer than `0.0005%` of pixels per band exceed `10000` (max `144` pixels in Clear `B12`; `49` pixels in Cloudy `B12`).

---

## 5. Cloud and Quality-Mask Availability

| Asset Type | Exists in These Products? | Actual Files & Contents Observed |
|---|---|---|
| **Cloud probability raster** (`MSK_CLDPRB`) | **No** | Not present in Sentinel-2 Level-1C Baseline `02.04` SAFE products. |
| **Scene classification layer** (`SCL`) | **No** | Level-2A product only; absent in both Level-1C products. |
| **Pixel-level raster cloud mask** (10 m `.jp2`/`.tif`) | **No** | No raster cloud mask file exists in either product. |
| **Cloud shadow mask** | **No** | Neither product contains any cloud-shadow mask (raster or vector). |
| **ESA vector cloud/cirrus mask** (`MSK_CLOUDS_B00.gml`) | **Yes (60 m vector GML)** | **Clear (`2015-08-26`):** 428 B, `0` polygons (`CLOUDY_PIXEL_PERCENTAGE = 0`).<br>**Cloudy (`2015-09-05`):** 178,157 B, `125` `MaskFeature` polygons (`82` `OPAQUE`, `43` `CIRRUS`) on 60 m-snapped UTM coordinates (`335640, 5491680...`), `CLOUDY_PIXEL_PERCENTAGE = 1.8036`. |
| **Defective-pixel mask** (`MSK_DEFECT_B*.gml`) | **Yes (vector GML)** | 13 files per product. Empty (`428` B) in 11 bands; `1` `QT_DEFECTIVE_PIXELS` feature each in `MSK_DEFECT_B10.gml` and `MSK_DEFECT_B12.gml` in both products. |
| **NoData / partial-correction mask** (`MSK_NODATA_B*.gml`) | **Yes (vector GML, incomplete vs. raster `0`s)** | 13 files per product. `QT_PARTIALLY_CORRECTED_PIXELS` features exist only in `B10` (1), `B11` (2), `B12` (1); the remaining 10 files are empty (`428` B) even though `0`-valued `NODATA` pixels actually exist in the bottom-right corner of **every** band (`B01` zeros at rows `1807..1829, cols 1823..1829` in Clear; rows `1773..1829, cols 1814..1829` in Cloudy). |
| **Saturation mask** (`MSK_SATURA_B*.gml`) | **Yes (vector GML, empty)** | All 13 files in both products are `428` B with `0` features (consistent with `0` pixels `== 65535` in all rasters). |
| **Detector footprint & technical quality** (`MSK_DETFOO_B*.gml`, `MSK_TECQUA_B*.gml`) | **Yes (vector GML)** | `MSK_DETFOO_B*.gml`: 6 `DETECTOR_FOOTPRINT` polygons per band in both products.<br>`MSK_TECQUA_B*.gml`: 6 `ANC_LOST` polygons per band in Clear (`2015-08-26`); empty (`428` B) in all 13 bands in Cloudy (`2015-09-05`). |

**Key implication:** Ready-made pixel-level 10 m cloud and cloud-shadow masks do **not** exist in these products. `MSK_CLOUDS_B00.gml` provides only coarse 60 m vector polygons for opaque/cirrus clouds in `2015-09-05`, and cannot be passed directly to `src/data/cloud_mask.py` (`load_cloud_mask` / `align_cloud_mask`), which requires a single-band raster mask.

---

## 6. `filenos.xlsx` Inspection and Patch Mapping

*(Environment note: `openpyxl` and `pandas` are missing from `.venv`, so the workbook was inspected read-only via Python's built-in `zipfile` and `xml.etree.ElementTree` without altering the environment or workbook.)*

- **Metadata (`docProps/core.xml`, `xl/workbook.xml`):** Created `2021-03-31T15:08:19Z` (`dc:creator = openpyxl`, `lastModifiedBy = lijun`), referencing an original Windows path `F:\lijun\data\graduatedata\cloudremoval\S2A\WHUS2-CRzip\CRMSSzip\`.
- **Worksheets:**
  1. **`train`** (`xl/worksheets/sheet1.xml`, dimension `A1:A13389`): `13,389` rows, Column `A` only, spanning `28` orbit/tile prefixes (`R006_T38PMB` through `R135_T35JPL`). **0 rows** match `T37UCQ`, `R064`, `20150826`, or `20150905`.
  2. **`test`** (`xl/worksheets/sheet2.xml`, dimension `A1:A3782`): `3,782` rows, Column `A` only, spanning `8` orbit/tile prefixes (`R003_T52SCF`, `R030_T56HLH`, `R052_T24MXV`, `R064_T37UCQ`, `R086_T05VPJ`, `R119_T46VDH`, `R136_T32PRR`, `R141_T13TEE`).
- **Columns & header structure:** Only Column `A` is populated in both sheets. There is **no header row** (e.g., `train` Row 1 = `/R006_T38PMB/1035.tif`; `test` Row 1 = `/R003_T52SCF/1000.tif`). Each cell stores a relative patch path `/R<orbit>_T<tile>/<patch_id>.tif`.
- **Exact records matching the two downloaded products:**
  - Sheet `test`, **Rows `1092`–`1922`** (`831` rows): all entries have prefix `/R064_T37UCQ/`, starting at Row `1092` (`/R064_T37UCQ/1.tif`) and ending at Row `1922` (`/R064_T37UCQ/999.tif`, sorted lexicographically). Numeric `<patch_id>` values range from `1` to `1764` (`1, 3, 4, ..., 1764`).
- **What is missing from `filenos.xlsx`:**
  1. **No SAFE product filenames or acquisition dates** (cannot verify from the workbook alone that `/R064_T37UCQ/` corresponds specifically to `20150826` and `20150905`, though tile `T37UCQ` and orbit `R064` match both downloaded SAFE names).
  2. **No cloudy vs. clear record distinction or explicit pairing column** (each row gives a single `.tif` patch path, not a cloudy/clear pair).
  3. **No spatial coordinates, row/column offsets, tile stride, or patch dimensions** (`width`, `height`, `row_off`, `col_off`, CRS, or bounding box are completely absent).

**Conclusion on patch mapping:** `filenos.xlsx` places `R064_T37UCQ` in the `test` split with 831 patch IDs out of `1..1764`, **but does not contain sufficient information to locate any patch ID geographically inside the `10980×10980` SAFE tile without external WHUS2-CR patch-cropping metadata/scripts.**

---

## 7. Spatial Alignment Assessment

- **Tile & CRS match:** Both products cover Sentinel-2 tile `T37UCQ` on relative orbit `R064` (`DESCENDING`) in identical CRS `EPSG:32637` (`WGS84 / UTM zone 37N`).
- **Grid & affine compatibility:** Identical resolutions (`10 m`, `20 m`, `60 m`), identical pixel dimensions (`10980×10980`, `5490×5490`, `1830×1830`), identical top-left origin `(300000.0, 5500020.0)`, and identical full-tile bounding box (`300000.0, 5390220.0, 409800.0, 5500020.0`).
- **Multi-resolution resampling within each product:** 20 m (`2×`) and 60 m (`6×`) bands share exact integer-aligned grid origins with the 10 m grid, so no CRS reprojection is needed, **but spatial upsampling of the 9 coarser bands (`B01, B05, B06, B07, B8A, B09, B10, B11, B12`) to the 10 m grid is strictly required** to form a 13-band `[13, H, W]` input tensor.
- **Pixel-to-pixel alignment between dates:** Matching tile ID and UTM grid definitions establish **nominal L1C grid compatibility**, **not** guaranteed sub-pixel co-registration. Level-1C multi-temporal orthorectification residuals (including `GIP_SPAMOD` geometric parameter differences — version `0007` on `2015-08-26` vs `0011` on `2015-09-05` — and sensor/DEM registration error) can cause sub-pixel to ~1-pixel shifts that cannot be verified without empirical image correlation on cloud-free tie points.
- **Boundary footprint mismatch:** `EXT_POS_LIST` and observed zero-pixel counts show a larger valid-data gap in the southeast corner on `2015-09-05` (`450` zero pixels at 60 m vs `74` on `2015-08-26`). Any evaluation crop must exclude this bottom-right corner.

---

## 8. DSen2-CR Compatibility Assessment

Comparison against `src/preprocessing/dsen2_cr_input.py`, `src/preprocessing/pipeline.py`, `src/data/geospatial_aligner.py`, and `src/inference/dsen2_cr_adapter.py`:

| Requirement / Contract | Project Code (`DSen2-CR` no-SAR) | Inspected WHUS2-CR L1C Products | Compatibility & Required Handling |
|---|---|---|---|
| **Channel count & order** | `DSEN2_CR_BAND_ORDER`: `B01, B02, B03, B04, B05, B06, B07, B08, B8A, B09, B10, B11, B12` (13 channels) | Single-band JP2 files explicitly named by band ID (`*_B01.jp2` ... `*_B12.jp2`, `*_B8A.jp2`) | **Compatible** when explicitly ordered by band ID (do not use `WHUS2-CR` resolution-grouped ordering). |
| **`B10` availability** | Required as channel index 10 (`1373.5 nm` cirrus band) | Present in both products (`1830×1830`, 60 m; Clear range `0–55`, Cloudy range `0–381`) | **Compatible** (unlike Level-2A products where `B10` is dropped). |
| **Spatial resolutions** | Common `[13, H, W]` grid; `align_rasters_to_grid` resamples inputs to `reference` grid | Native 10 m (`B02,B03,B04,B08`), 20 m (`B05,B06,B07,B8A,B11,B12`), 60 m (`B01,B09,B10`) | **Requires resampling** 20 m and 60 m bands to the 10 m grid (`B02` reference). Cropping/windowing before full-tile `float32` stacking is advisable to avoid allocating full `10980×10980×13` (~6.3 GB `float32` / ~12.5 GB `float64`) arrays. |
| **Radiometric scaling** | `clip(image, 0, 10000).astype(float32) / 2000.0` → `[0, 5]` | Baseline `02.04`, `QUANTIFICATION_VALUE = 10000`, no `RADIO_ADD_OFFSET`, `uint16` | **Directly compatible.** `DN / 10000` equals TOA reflectance, matching SEN12MS-CR L1C scaling (`[0, 1]` reflectance → `[0, 5]`). Very rare pixels `>10000` (`<0.0005%`) are safely clipped; `0` pixels `== 65535`. |
| **NoData handling** | `preprocess_sample` rejects any `NaN` produced by `align_rasters_to_grid(..., dst_nodata=np.nan)` | JP2 `nodata = None`, but `0` (`SPECIAL_VALUES: NODATA`) appears in SE corner (`0.000%–0.018%`) | **Requires explicit crop/handling:** passing `image_src_nodata=0` rejects patches touching the SE corner; interior crops away from SE corner contain zero `0`-valued pixels. |
| **Cloud mask input** | `preprocess_sample` requires `cloud_mask_path` (single-band raster with explicit 0/1 classes) | No raster cloud mask exists (`MSK_CLOUDS_B00.gml` is 60 m vector polygons) | **Gap:** Cannot run `preprocess_sample` directly without rasterizing `MSK_CLOUDS_B00.gml` or adding a mask-optional/ROI evaluation path. |

---

## 9. Scientific Limitations

1. **Ten-day temporal gap (`2015-08-26` to `2015-09-05`):** The target (`t0`) precedes the cloudy acquisition (`t1`) by 10 days. Any pixelwise metric (MAE, RMSE, PSNR, SSIM in `src/evaluation/metrics.py`) compares the reconstructed `t1` image against a `t0` surface captured 10 days earlier.
2. **Vegetation, agriculture, and land-cover change:** Tile `T37UCQ` spans ~48.6°N–49.6°N, 36.2°E–37.8°E in late August to early September—an active harvest/senescence period where agricultural fields, soil moisture, tillage, and water turbidity/surface state can legitimately change within 10 days.
3. **Atmospheric and illumination differences:** Clear-sky median values differ substantially between the two dates even outside the `1.8036%` cloud mask—for example, `B01` p50 rises from `1186` to `1594`, `B02` p50 rises from `966` to `1325`, while water-vapor band `B09` p50 drops from `957` to `424`, alongside a solar zenith shift (`39.92°` → `43.29°`) and Earth–Sun distance `U` shift (`0.9779` → `0.9824`). These scene-wide radiometric shifts are unrelated to clouds.
4. **Cloud-shadow effects:** Neither product provides a cloud-shadow mask. Shadows adjacent to the 82 opaque / 43 cirrus polygons on `2015-09-05` darken clear pixels in `t1` relative to `t0`, creating error signals that cannot be separated from land-cover change without shadow delineation.
5. **Confounding of pixelwise MAE, RMSE, and PSNR:** On real multi-temporal pairs, total error equals `reconstruction_error + temporal_surface_change + atmospheric/solar_shift + misregistration`. Moreover, with only `1.8036%` cloud cover across the entire tile, whole-tile MAE/RMSE/PSNR would be ~98% dominated by non-cloud temporal and atmospheric differences rather than cloud-removal fidelity. Quantitative evaluation therefore must be restricted to explicitly localized cloudy regions and interpreted strictly as **conditional real-pair consistency**, not isolated spectral accuracy.

---

## 10. Verified Facts Versus Assumptions

| Category | Statement | Evidence Basis |
|---|---|---|
| **Verified Fact** | `C:\S2DATA` does not exist; the extracted SAFE folders reside in `C:\Users\Rahul\Downloads\S2DATA\`. | PowerShell filesystem inspection |
| **Verified Fact** | Both products are Sentinel-2A L1C, Baseline `02.04`, Orbit `R064`, Tile `T37UCQ`, `EPSG:32637`, identical `10980×10980` / `5490×5490` / `1830×1830` grids, `QUANTIFICATION_VALUE = 10000`, no `RADIO_ADD_OFFSET`. | `MTD_MSIL1C.xml`, `MTD_TL.xml`, `rasterio` |
| **Verified Fact** | All 13 bands (`B01`–`B12`, `B8A`) exist in both products with `0` saturated (`65535`) pixels and SE-corner `NODATA = 0` pixels (`74` vs `450` at 60 m). | `rasterio` pixel histograms & coordinates |
| **Verified Fact** | `AUX_DATA` is empty; `FORMAT_CORRECTNESS_FLAG = FAILED` is caused exclusively by `Ecmwf` check (`ECMWF_DATA_REF = ...FAKE...`). | `MTD_MSIL1C.xml`, `FORMAT_CORRECTNESS.xml` |
| **Verified Fact** | `filenos.xlsx` has two headerless single-column sheets (`train`, `test`), with 831 `/R064_T37UCQ/<id>.tif` rows in `test` (rows `1092`–`1922`) and no coordinates or SAFE names. | Direct OOXML XML parsing (`zipfile` + `ET`) |
| **Verified Fact** | `2015-09-05` `MSK_CLOUDS_B00.gml` contains 82 `OPAQUE` + 43 `CIRRUS` 60 m polygons (`1.8036%` cloud cover); `2015-08-26` contains `0` (`0.0%`). | `MSK_CLOUDS_B00.gml`, `MTD_TL.xml` |
| **Assumption / Unverified** | Whether the 831 `/R064_T37UCQ/*.tif` patches in `filenos.xlsx` use a `256×256` non-overlapping grid (`42×42 = 1764` at 10 m) or another cropping scheme. | Suggested numerically (`max ID = 1764`, `10980 // 256 = 42`), **not** verifiable from `filenos.xlsx` or SAFE files alone |
| **Assumption / Unverified** | Exact sub-pixel alignment (`< 1` pixel) between `2015-08-26` and `2015-09-05` acquisitions. | Nominal grid matches, but sub-pixel co-registration was not measured |

---

## 11. Unresolved Questions

1. **Exact WHUS2-CR patch grid definition:** What patch dimensions, stride, origin offset, and band-stacking/resampling rules produced patch IDs `1`–`1764` in `R064_T37UCQ`, and which of the 831 retained `test` IDs actually intersect the `1.8036%` cloud polygons in `2015-09-05`?
2. **Cloud-mask strategy for evaluation:** Should a bounded evaluation crop rasterize `MSK_CLOUDS_B00.gml` (60 m vector polygons) to the 10 m grid, or require an external/verified pixel-level cloud + shadow mask before computing cloud-region metrics?
3. **Sub-pixel registration & atmospheric bias:** What is the empirical spatial shift and clear-sky radiometric offset between `2015-08-26` and `2015-09-05` on cloud-free interior crops?

---

## 12. Recommended Next Step

1. **Do not** attempt to recreate all 831 `filenos.xlsx` patches by guessing crop coordinates. Instead, check the official WHUS2-CR cropping script (`GitHub: Neooolee/WHUS2-CR`) if exact `filenos.xlsx` ID correspondence is required, **or** explicitly define a single documented, reproducible 10 m interior evaluation ROI (e.g., `256×256` or `512×512`) centered over one of the verified `OPAQUE`/`CIRRUS` polygons in `MSK_CLOUDS_B00.gml` (away from the southeast `NODATA=0` edge).
2. Keep raw SAFE products untouched in `C:\Users\Rahul\Downloads\S2DATA\` (and note the path difference vs. `C:\S2DATA`), explicitly map bands by ID to `DSEN2_CR_BAND_ORDER`, resample 20 m/60 m bands to the 10 m `B02` grid, and report any future real-pair metrics strictly as **conditional multi-temporal comparisons** alongside clear-sky baseline differences and visual inspection.

---

## Final Verdict

**PARTIALLY — preparation is possible but specific information remains unresolved.**

**Evidence:** Both Sentinel-2A Level-1C SAFE products are complete, share identical tile (`T37UCQ`), orbit (`R064`), CRS (`EPSG:32637`), and `10 m / 20 m / 60 m` grid definitions, contain all 13 bands (`B01`–`B12`, `B8A`) including `B10`, and match DSen2-CR's Baseline `02.04` radiometric scaling (`QUANTIFICATION_VALUE = 10000`, no `RADIO_ADD_OFFSET`). Moreover, `2015-08-26` (`0.0%` clouds) and `2015-09-05` (`1.8036%` clouds, 82 `OPAQUE` + 43 `CIRRUS` polygons in `MSK_CLOUDS_B00.gml`) provide a usable real cloudy/clear scene pair for a bounded pilot crop. However, preparation as a fully rigorous, benchmark-grade WHUS2-CR evaluation sample remains incomplete because `filenos.xlsx` lacks patch coordinates/offsets and product pairing metadata, no 10 m pixel-level cloud or cloud-shadow raster mask exists, and the 10-day temporal gap introduces documented atmospheric and illumination shifts that confound pixelwise metrics.
