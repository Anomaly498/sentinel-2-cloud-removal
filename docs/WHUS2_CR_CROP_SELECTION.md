# WHUS2-CR — Bounded Evaluation Crop Selection

**Date:** 2026-12-06  
**Prerequisite:** [WHUS2_CR_PRODUCT_INSPECTION.md](file:///C:/collegeProject/Sentinel2-Cloud-Removal/docs/WHUS2_CR_PRODUCT_INSPECTION.md)  
**Scope:** Read-only spatial selection of candidate cloudy/clear evaluation crops using the georeferenced Sentinel-2A Level-1C grids and the 5 September 2015 ESA `MSK_CLOUDS_B00.gml` cloud polygons. No files were modified, resampled, or generated, and no DSen2-CR inference was executed.

---

## 1. GML Cloud Mask Geometry & Coordinate Reference

- **File inspected:**  
  `C:\Users\Rahul\Downloads\S2DATA\S2A_MSIL1C_20150905T083736_N0204_R064_T37UCQ_20150905T084002.SAFE\GRANULE\L1C_T37UCQ_A001062_20150905T084002\QI_DATA\MSK_CLOUDS_B00.gml`
- **Root & ID:** `{http://www.opengis.net/eop/2.0}Mask`, `gml:id="S2A_OPER_MSK_CLOUDS_EPA__20161012T095728_A001062_T37UCQ_B00_MSIL1C"`.
- **Coordinate Reference System (`<gml:Envelope>`):** `srsName="urn:ogc:def:crs:EPSG:8.7:32637"` (`WGS84 / UTM zone 37N`, matching `EPSG:32637` in both SAFE products' `MTD_TL.xml` and `.jp2` headers).
- **GML Bounding Extent:**
  - `lowerCorner`: `300060 5425380`
  - `upperCorner`: `409800 5500020`
- **Polygon Inventory & Grid Quantization:**
  - `82` `OPAQUE` polygons and `43` `CIRRUS` polygons (`125` `MaskFeature` entries total).
  - Every polygon vertex is an exact multiple of `60 m` (`X mod 60 == 0`, `Y mod 60 == 0`).
  - Rasterized onto the full `10980×10980` 10 m tile grid (`transform = (10.0, 0.0, 300000.0, 0.0, -10.0, 5500020.0)`):
    - `OPAQUE`: `874,656` px (`0.7255%`)
    - `CIRRUS`: `1,307,268` px (`1.0843%`)
    - Union (`OPAQUE ∪ CIRRUS`): `2,181,924` px (`1.8098%`, consistent with `CLOUDY_PIXEL_PERCENTAGE = 1.8036` in `MTD_TL.xml`).

---

## 2. Candidate Crop Selection Criteria

- **Window size:** `512 × 512` pixels at 10 m (`5,120 m × 5,120 m` = `262,144` pixels). This provides ample surrounding clear context alongside cloud cover, and tiles cleanly into `4 × 4 = 16` non-overlapping `128 × 128` DSen2-CR patches (or `2 × 2 = 4` `256 × 256` patches).
- **Multi-resolution origin alignment:** Top-left 10 m offsets `(row_off, col_off)` were constrained to multiples of `6` (`row_off % 6 == 0`, `col_off % 6 == 0`) so the crop origin aligns identically on the 10 m, 20 m (`2×`), and 60 m (`6×`) grids.
- **Cloud & context balance:** Target `~20%–50%` cloud coverage (`50%–80%` outside GML cloud polygons for surrounding clear context). *(Note: a scan of `512×512` windows across the tile found `0` windows with `>= 8%` of both `OPAQUE` and `CIRRUS` simultaneously within `20%–60%` total cloud cover, because opaque and cirrus polygons are mostly spatially separated.)*
- **NoData exclusion:** Require `0` NoData (`== 0`) pixels across all 13 bands in both the `2015-08-26` Clear and `2015-09-05` Cloudy products (avoiding the southeast swath-edge `NODATA=0` corner).

---

## 3. Candidate Crop Comparison

All three candidates are spatially disjoint `512 × 512` (10 m) windows verified identically on both:
- **Cloudy (`2015-09-05`):** `S2A_MSIL1C_20150905T083736_N0204_R064_T37UCQ_20150905T084002.SAFE`
- **Clear (`2015-08-26`):** `S2A_MSIL1C_20150826T084006_N0204_R064_T37UCQ_20150826T084003.SAFE`

| Property | Candidate 1: West Opaque (**Recommended**) | Candidate 2: North Opaque | Candidate 3: Cirrus Dominant |
|---|---|---|---|
| **10 m Window (`row, col, H, W`)** | `row=4092..4604`, `col=636..1148` (`512×512`) | `row=2430..2942`, `col=5376..5888` (`512×512`) | `row=1440..1952`, `col=9696..10208` (`512×512`) |
| **Corresponding Clear 10 m Window** | Identical: `row=4092..4604`, `col=636..1148` | Identical: `row=2430..2942`, `col=5376..5888` | Identical: `row=1440..1952`, `col=9696..10208` |
| **20 m Window (`5490×5490` grid)** | `row=2046..2302`, `col=318..574` (`256×256`) | `row=1215..1471`, `col=2688..2944` (`256×256`) | `row=720..976`, `col=4848..5104` (`256×256`) |
| **60 m Window (`1830×1830` grid)** | `row=682..768`, `col=106..192` (`86×86`, covers `5160 m`) | `row=405..491`, `col=896..982` (`86×86`, covers `5160 m`) | `row=240..326`, `col=1616..1702` (`86×86`, covers `5160 m`) |
| **UTM Bounds (`EPSG:32637`)** | `X=[306360, 311480]`<br>`Y=[5453980, 5459100]` | `X=[353760, 358880]`<br>`Y=[5470600, 5475720]` | `X=[396960, 402080]`<br>`Y=[5480500, 5485620]` |
| **GML Total Cloud Coverage** | **34.29%** (`89,880 / 262,144` px) | **35.60%** (`93,324 / 262,144` px) | **35.10%** (`92,016 / 262,144` px) |
| **GML `OPAQUE` / `CIRRUS` Split** | `34.29%` `OPAQUE` / `0.00%` `CIRRUS` | `35.60%` `OPAQUE` / `0.00%` `CIRRUS` | `0.00%` `OPAQUE` / `35.10%` `CIRRUS` |
| **Surrounding Non-Cloud Context** | `65.71%` (`172,264` px) | `64.40%` (`168,820` px) | `64.90%` (`170,128` px) |
| **NoData (`== 0`) Across All 13 Bands** | **0 px** (Clear) / **0 px** (Cloudy) | **0 px** (Clear) / **0 px** (Cloudy) | **0 px** (Clear) / **0 px** (Cloudy) |
| **Clear `B02` / `B04` (min, p50, max)** | `B02`: `761, 990, 1612`<br>`B04`: `356, 902, 2073` | `B02`: `731, 863, 2935`<br>`B04`: `301, 535, 3161` | `B02`: `725, 949, 3073`<br>`B04`: `315, 803, 3338` |
| **Cloudy `B02` / `B04` (min, p50, max)** | `B02`: `1142, 2600, 6290`<br>`B04`: `658, 2438, 6525` | `B02`: `928, 2363, 4863`<br>`B04`: `451, 2192, 4966` | `B02`: `1164, 1423, 2412`<br>`B04`: `672, 1181, 2537` |
| **Cirrus `B10` (Clear max vs Cloudy max)** | `20` vs `280` (p50: `13` vs `68`) | `19` vs `169` (p50: `14` vs `62`) | `19` vs `375` (p50: `14` vs `60`) |

---

## 4. Alignment & NoData Verification

- **CRS & Transform Match:** For every one of the 13 bands (`B01`–`B12`, `B8A`), `rasterio` verified identical `CRS` (`EPSG:32637`) and identical `Affine` transforms between the `2015-08-26` Clear product and `2015-09-05` Cloudy product.
- **NoData Verification:** Windowed reads across **all 13 bands** in both products confirmed **zero `0`-valued pixels** in all three candidates.
- **60 m Boundary Note:** Because `512` is not divisible by `6` (`512 = 85 × 6 + 2`), the 60 m bands (`B01, B09, B10`) require an `86 × 86` source window (`5,160 m × 5,160 m`) when cropping prior to 10 m resampling so the southern and eastern 20 m edges of the `512 × 512` 10 m target grid are fully covered without boundary NaNs.

---

## 5. Limitations

1. **No cloud-shadow mask:** `MSK_CLOUDS_B00.gml` delineates only `OPAQUE` and `CIRRUS` cloud polygons on a 60 m grid; cloud shadows cast onto adjacent clear pixels in `2015-09-05` are **not** identified.
2. **60 m polygon quantization:** GML vertices are snapped to `60 m` (`6 × 6` 10 m pixels), so pixel-exact cloud edges at 10 m resolution are approximate.
3. **Ten-day temporal gap (`2015-08-26` vs `2015-09-05`):** The two acquisitions are not temporally identical; clear-sky median reflectance and solar/atmospheric conditions differ between dates, so pixelwise comparisons against `2015-08-26` remain conditional real-pair evaluations.
4. **No `filenos.xlsx` tie:** As established in `docs/WHUS2_CR_PRODUCT_INSPECTION.md`, `filenos.xlsx` lacks coordinates and offsets; these candidates are derived strictly from the georeferenced SAFE grids and GML cloud polygons, not inferred from `filenos.xlsx`.

---

## 6. Recommended Candidate

**Recommend: Candidate 1 (`Cand_1_West_Opaque`)**
- **10 m Window:** `row_off = 4092`, `col_off = 636`, `height = 512`, `width = 512` (`rows 4092..4604`, `cols 636..1148`)
- **UTM Bounds (`EPSG:32637`):** `X = [306360, 311480]`, `Y = [5453980, 5459100]` (`5.12 km × 5.12 km`)
- **Rationale:**
  1. **Optimal cloud-to-context ratio:** `34.29%` `OPAQUE` cloud coverage leaves `65.71%` surrounding clear context for spatial conditioning in DSen2-CR.
  2. **Strongest opaque cloud contrast:** Cloudy `B02`/`B04` peaks (`6290`/`6525`) are substantially higher than the clear reference (`1612`/`2073`), ensuring a genuine optically thick cloud-removal test rather than thin haze alone.
  3. **Zero NoData & clean grid alignment:** `0` NoData pixels across all 13 bands in both products, exact `60 m`-aligned top-left origin (`4092 % 6 == 0`, `636 % 6 == 0`), and `512 × 512` dimensions that divide evenly into `128 × 128` DSen2-CR patches.
