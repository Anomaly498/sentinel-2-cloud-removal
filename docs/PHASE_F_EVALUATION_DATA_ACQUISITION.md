# Phase F — Evaluation Data Source and Acquisition Report

**Date:** 2026-12-06  
**Outcome:** source investigation completed; image-payload acquisition blocked before any sample arrays were returned.

## Executive result

No cloudy/target image samples were acquired. The strongest primary source is the official SEN12MS-CR release at MediaTUM (TUM record 1554803), but the documented seasonal TAR archives are approximately 24.87 GB each for spring clear and cloudy imagery. The source material inspected did not expose an individual-patch download endpoint, so those archives were not fetched.

The documented Hugging Face mirror provides row-level binary cloudy/target/SAR fields and points back to MediaTUM. A one-row Dataset Viewer filter is the only examined route sized appropriately for a small subset. Its `/splits` endpoint returned HTTP 200, but a filtered request for the first exact held-out sample timed out once and then returned HTTP 503 on a 50-second retry. The two other sample records were not requested after this failure.

The official DSen2-CR split CSV was acquired as metadata only. It identified three candidate records in three different held-out ROIs, but it does not contain imagery. The machine-readable manifest at `data/raw/sen12ms-cr/phase_f_evaluation_20261206/manifest.json` records these as candidates with null paths and hashes; it does not represent them as acquired or verified samples.

**Conclusion:** the project does not yet have a new trustworthy scientific evaluation dataset. The existing p100–p102 arrays remain provisional. No model metrics were computed from the candidate rows.

## Candidate sample selection from the original split list

The original DSen2-CR README describes split code `3` as test. The downloaded list has 10,693 rows with code 3 across 10 ROIs. To avoid repeating adjacent patches from one ROI, the following candidate filename from each of three seasons/ROIs was selected before attempting image-row retrieval:

| Season | Scene/ROI | Patch token | Original split-list filename | Split code |
|---|---:|---:|---|---:|
| spring | 106 | 0 | `ROIs1158_spring_106_0.tif` | 3 (test) |
| summer | 119 | 0 | `ROIs1868_summer_119_0.tif` | 3 (test) |
| fall | 139 | 1 | `ROIs1970_fall_139_1.tif` | 3 (test) |

The corresponding mirror filter keys were expected to be `spring / scene 106 / p0`, `summer / scene 119 / p0`, and `fall / scene 139 / p1`. The saved retrieval run log records attempts for the three candidates; the targeted first request and its retry are separately recorded below. All candidate attempts failed before a row was returned. These are **candidate IDs derived from the upstream split-list filenames**, not confirmed Hugging Face records. The split CSV's code 3 does establish that the listed files are in the DSen2-CR test partition according to its README; it does not prove that the mirror has those exact rows or that the pretrained checkpoint used an identical reprocessed split.

## Source comparison

| Source | Provenance and license | Pairing, channels and grids | Access and size | Decision |
|---|---|---|---|---|
| Official SEN12MS-CR / MediaTUM record 1554803 | Hosted by the Technical University of Munich library/data repository; this is the primary release. SEN12MS-CR is described in Ebel et al. (2020). The project release is distributed under CC BY 4.0; cite the dataset and paper and retain attribution. | Dataset documentation says every sample is a cloudy/clear/SAR triplet, patch-wise co-registered, 13 optical bands, and fully preprocessed. The common patch grid is 10 m. Original DSen2-CR documents channel-index identities and reads source TIFF bands in stored order. The exact upstream resampling method for 20 m/60 m bands is still undocumented. | MediaTUM and the original DSen2 unpack instructions expose seasonal archives, not an inspected individual-file endpoint. The upstream download script reports archive sizes in 512-byte disk sectors: spring clear `48,568,904` sectors ≈ 24,867,278,848 bytes; spring cloudy `48,569,368` sectors ≈ 24,867,516,416 bytes. These are script-derived estimates, not newly measured HTTP lengths. | Strongest identity and scientific provenance, but no acceptable per-patch access method was established. Neither archive was downloaded. |
| `Hermanni/sen12mscr` Hugging Face mirror | The card calls itself a reorganized mirror of MediaTUM ID 1554803 and declares CC BY 4.0. This is a documented derivative, not the primary host; no independent payload comparison to TUM files was possible. | A single row contains its season, scene, patch, cloudy, target, SAR, and shapes, giving useful record-level pairing within the mirror. Card documents optical `int16` HWC `[256,256,13]` and SAR `float32`. It does not supply per-band labels, CRS, affine transform, pixel resolution, dates, or source checksums. Band order is supported by the upstream DSen2 convention, but the mirror's conversion chain was not independently verified for any downloaded payload. | Parquet scene shards are large (the previously inspected spring scene-1 shard was listed around 2.52 GB). Dataset Viewer `/filter` is intended to retrieve matching records without downloading those shards. One row was estimated in earlier recovery notes at about 5.24 MB base64 for all three binary arrays; no response size was measured here. | Best small-subset route, but the exact filter request did not return a row. |
| DSen2-CR `datasetfilelist.csv` on Google Drive | Linked as the full patch list by the original DSen2-CR README. It provides split code, modality folder names, and a common image filename. The list is split metadata, not image data. | It maps a test filename to a paired clear/cloudy filename convention and identifies the official DSen2 test ROI split. It does not contain pixel arrays or geospatial metadata. | 8,827,867 bytes, downloaded from the README's linked Drive file; SHA-256 `74f82e3108a340abcd7be6606d635cc681a28de5f11962ce20f82556a55ce777`. Stored at `data/raw/sen12ms-cr/phase_f_evaluation_20261206/source/datasetfilelist.csv` (ignored by Git). | Used only to choose distinct held-out candidate ROIs; it is not counted as an evaluation sample. |

### Band order and radiometry evidence

The canonical DSen2-CR optical sequence is `B01, B02, B03, B04, B05, B06, B07, B08, B8A, B09, B10, B11, B12`. The original DSen2-CR `feature_detectors.py` maps channel indices to these spectral names, and `dataIO.py` reads TIFF channels in stored order without a channel permutation. The official dataset describes 13 Sentinel-2 optical channels. This documents the model/source convention; it does not attach names to the unreturned mirror payload channels.

The mirror's documented optical values are raw `int16` HWC values, not model-normalized inputs. The pretrained DSen2-CR transform is `clip(image, 0, 10000) / 2000`; none of the candidate samples' values or dtype could be inspected in this task. The official dataset's common grid and co-registration are dataset-level documentation. No CRS or affine transform is present in the mirror schema, so candidate-specific geospatial grid equality cannot be measured from a row response alone.

### License and usage notes

Both the SEN12MS-CR release and the mirror declare CC BY 4.0 in the inspected documentation. Any use should cite Ebel et al. (2020), link to the MediaTUM record and include appropriate attribution. The original DSen2-CR code repository has its own software license, which is separate from the dataset license.

## Acquisition attempts and exact outcomes

1. **Official split metadata:** downloaded the CSV linked from [the original DSen2-CR README](https://github.com/ameraner/dsen2-cr). HTTP 200, `application/octet-stream`, 8,827,867 bytes, 158,264 rows, SHA-256 recorded above. It has tab-separated columns: split code, SAR folder, clear optical folder, cloudy optical folder, filename. No image samples were included.
2. **Hugging Face split metadata:** requested `https://datasets-server.huggingface.co/splits?dataset=Hermanni%2Fsen12mscr`; HTTP 200, 245-byte JSON listed `train`, `validation`, and `test`. The mirror README says the data are not pre-split and points readers to the DSen2-CR split list; this discrepancy means the viewer's split names cannot be assumed to match the DSen2-CR split without checking exact record membership.
3. **Bounded candidate row requests:** the targeted request used `dataset=Hermanni/sen12mscr`, `config=default`, `split=test`, `where="season"='spring' AND "scene"='106' AND "patch"='p0'`, `offset=0`, `length=1`. It timed out while reading after 12 seconds; one 50-second retry returned HTTP 503. The saved retrieval run log records HTTP 503 failures for the spring, summer, and fall candidates against the mirror's `validation` and `test` split names. No response body, content length, row IDs, or image payload was received for any candidate. No further sources or large downloads were attempted.

Exact request URL:

`https://datasets-server.huggingface.co/filter?dataset=Hermanni%2Fsen12mscr&config=default&split=test&where=%22season%22%3D%27spring%27%20AND%20%22scene%22%3D%27106%27%20AND%20%22patch%22%3D%27p0%27&offset=0&length=1`

The p100–p102 records from the earlier task are not part of this selected subset. No seasonal TAR archive, Parquet shard, or image payload was downloaded. No existing array, checkpoint or prediction was overwritten.

## Verification status

| Requirement | Status |
|---|---|
| 3–5 actual image pairs acquired | **Not met** — 0 image samples recovered. |
| Sample identities selected from different official test ROIs | Candidate identifiers selected from three different ROIs; mirror rows not confirmed. |
| Record-level cloudy/target pairing | Not verified for candidate images; no row returned. |
| 13-band channel order for selected payloads | No payload to verify. Upstream order is documented, but no record-specific conversion chain was validated. |
| Common grid and 10 m resolution | Documented at SEN12MS-CR dataset level; not independently checked for candidate files. |
| CRS/affine, dimensions, dtype and pixel values | Not available for candidate records because no image record returned. Dtype/shape are only documented by the mirror schema. |
| SHA-256 hashes for image payloads | None; no image bytes were received. Split-list hash is metadata only. |
| Reproducible retrieval | Candidate keys, exact first query, split list URL and split-list checksum are recorded; a successful image request is not reproducible yet. |

The machine-readable status and candidate records are in `data/raw/sen12ms-cr/phase_f_evaluation_20261206/manifest.json`. It marks all candidate image paths, payload hashes, row IDs and record-level verification fields as unavailable rather than filling them with inferred values.

## Readiness and next step

Do not calculate new reconstruction metrics or claim accuracy improvement from these candidates. The source choice and intended held-out ROIs are documented, but the image pairs were not recovered. The next step requires either Dataset Viewer availability for a small exact-row filter, or a separately approved way to selectively retrieve exact TIFF members from the official MediaTUM archives. Do not fetch the 24.9 GB seasonal archives for this three-sample subset. If neither selective path becomes available, keep p100–p102 labeled provisional and decide whether to use a different dataset whose paired georeferenced samples can be downloaded individually.

## References

- [Official SEN12MS-CR dataset page](https://patricktum.github.io/cloud_removal/sen12mscr/) — paired/co-registered optical and SAR patches, 13 optical bands, 175 ROIs and 2018 coverage; MediaTUM download and citations.
- [Ebel et al. (2020), SEN12MS-CR paper](https://elib.dlr.de/138015/1/09211498.pdf) — dataset description and scientific context.
- [Original DSen2-CR repository README](https://github.com/ameraner/dsen2-cr) — split semantics, file naming, official dataset link and split CSV link.
- [Original DSen2-CR data loader](https://github.com/ameraner/dsen2-cr/blob/main/Code/tools/dataIO.py) and [band-index code](https://github.com/ameraner/dsen2-cr/blob/main/Code/tools/feature_detectors.py) — stored channel order, radiometric preprocessing and band-index conventions.
- [Original datasetfilelist.csv](https://drive.google.com/file/d/1e1u1ARVf4rRYugiyI-pYrVcK29drvIq5/view?usp=sharing) — downloaded split/file mapping metadata.
- [Hugging Face mirror card](https://huggingface.co/datasets/Hermanni/sen12mscr) — source linkage to MediaTUM record 1554803, schema, decoding, shape, dtype and license.
- [Hugging Face Dataset Viewer filter documentation](https://huggingface.co/docs/dataset-viewer/en/filter) — row-level filter route and query parameters.
- [Upstream archive-size/download script](https://github.com/PatrickTUM/SEN12MS-CR-TS/blob/master/util/dl_data.sh) — MediaTUM archive URLs and size values; script states its size check is in 512-byte disk sectors.

